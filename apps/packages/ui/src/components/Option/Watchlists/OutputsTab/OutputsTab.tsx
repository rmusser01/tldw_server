import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  InputNumber,
  Input,
  Modal,
  Popover,
  Select,
  Space,
  Table,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useAntdModal } from "@/hooks/useAntdModal"
import type { ColumnsType } from "antd/es/table"
import {
  AlertTriangle,
  CheckCircle2,
  Clock3,
  Download,
  Eye,
  FileText,
  Pause,
  Play,
  PlusCircle,
  RefreshCw,
  RotateCcw,
  Trash2,
  XCircle
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { useUndoNotification } from "@/hooks/useUndoNotification"
import { Alert, Badge, type BadgeVariant } from "@/components/ui/primitives"
import { tagColorToBadgeVariant } from "../shared/StatusTag"
import {
  useInvalidateWatchlists,
  useIsCurrentWatchlistsAccount,
  useWatchlistsAccountGeneration,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import { ReplacementReportNotice } from "../shared/ReplacementReportNotice"
import { useWatchlistsStore } from "@/store/watchlists"
import {
  createWatchlistOutput,
  deleteWatchlistOutput,
  getWatchlistOutputEvidence,
  fetchWatchlistJobs,
  fetchWatchlistOutputs,
  fetchWatchlistTemplates,
  fetchWatchlists,
  getWatchlistOutput,
  getWatchlistOutputDownloadPath,
  downloadWatchlistOutput,
  downloadWatchlistOutputBinary,
  restoreWatchlistOutput
} from "@/services/watchlists"
import {
  createWatchlistArtifactObjectUrl,
  fetchWatchlistArtifactBlob,
  revokeWatchlistArtifactObjectUrl
} from "@/services/watchlists-artifacts"
import type { WatchlistOutput, WatchlistTemplate } from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import { trackWatchlistsOnboardingTelemetry } from "@/utils/watchlists-onboarding-telemetry"
import { OutputPreviewDrawer } from "./OutputPreviewDrawer"
import {
  buildDeliveryDisclosureSummary,
  buildRegenerateOutputRequest,
  createOutputMetadataLabels,
  getDeliveryStatusLabel,
  getOutputArtifactLabel,
  getOutputArtifactTagColor,
  getOutputDeliveryStatuses,
  getOutputFileExtension,
  getOutputMimeType,
  getOutputReportReadiness,
  getOutputReportSnapshotAvailable,
  getOutputTemplateName,
  getOutputTemplateVersion,
  getReadinessLabel,
  getReadinessTagColor,
  getAlertCount,
  getSourceCount,
  getWeakEvidenceWarningCount,
  isAudioOutput
} from "./outputMetadata"
import { originalReportInputs, reportFailure, reportsOnly } from "./reportInputs"
import { ReportBuilderDrawer } from "./ReportBuilderDrawer"
import { getTemplateDisplay } from "../TemplatesTab/template-display"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"

const EMPTY_OUTPUTS: WatchlistOutput[] = []
const EMPTY_TEMPLATES: WatchlistTemplate[] = []
const OUTPUTS_ADVANCED_FILTERS_STORAGE_KEY = "watchlists:outputs:advanced-filters:v1"
const SENSITIVE_LOG_VALUE_PATTERN =
  /\b(authorization|x-api-key|api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|token|secret|password)\b\s*[:=]\s*("[^"]+"|'[^']+'|[^\s,;)}\]]+)/gi
const BEARER_LOG_VALUE_PATTERN = /\bBearer\s+[A-Za-z0-9._~+/=-]+/gi

const getSafeLogErrorMessage = (err: unknown): string => {
  const message = sanitizeServerErrorMessage(err, "Request failed")
  return message
    .replace(BEARER_LOG_VALUE_PATTERN, "Bearer [REDACTED]")
    .replace(SENSITIVE_LOG_VALUE_PATTERN, "$1=[REDACTED]")
}

const readStoredDisclosureState = (key: string): boolean | null => {
  if (typeof window === "undefined") return null
  try {
    const raw = window.localStorage.getItem(key)
    if (raw === "1") return true
    if (raw === "0") return false
  } catch {
    // Ignore storage errors and use default fallback.
  }
  return null
}

const persistDisclosureState = (key: string, value: boolean): void => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(key, value ? "1" : "0")
  } catch {
    // Ignore storage errors and keep UI functional.
  }
}

const normalizeDeliverySnapshot = (metadata: unknown): string => {
  const deliveries = getOutputDeliveryStatuses(metadata)
  if (!deliveries.length) return ""
  return deliveries
    .map((delivery) => `${delivery.channel}:${delivery.status}`.toLowerCase())
    .sort()
    .join("|")
}

const normalizeDeliveryStatusValue = (value: unknown): string =>
  String(value || "").trim().toLowerCase()

const DELIVERY_ISSUE_STATUSES = new Set(["failed", "error", "partial", "warning"])
const DELIVERY_ISSUES_FILTER_VALUE = "issues"

const deliveryStatusToBadgeVariant = (status: string): BadgeVariant => {
  const normalized = normalizeDeliveryStatusValue(status)
  if (normalized === "sent" || normalized === "stored" || normalized === "success") return "success"
  if (normalized === "partial" || normalized === "warning") return "warning"
  if (normalized === "queued" || normalized === "pending" || normalized === "in_progress") return "info"
  if (normalized === "failed" || normalized === "error") return "danger"
  return "secondary"
}

const hasOutputDeliveryIssue = (output: WatchlistOutput): boolean =>
  getOutputDeliveryStatuses(output.metadata).some((delivery) =>
    DELIVERY_ISSUE_STATUSES.has(normalizeDeliveryStatusValue(delivery.status))
  )

export const OutputsTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const modal = useAntdModal()
  const { isConstrained } = useWatchlistsViewport()
  const outputMetadataLabels = useMemo(() => createOutputMetadataLabels(t), [t])

  // Store state
  const replacementReport = useWatchlistsStore(s => s.replacementReport)
  const setReplacementReport = useWatchlistsStore(s => s.setReplacementReport)
  const reportSelection = useWatchlistsStore(s => s.reportSelection)
  const outputsPage = useWatchlistsStore((s) => s.outputsPage)
  const outputsPageSize = useWatchlistsStore((s) => s.outputsPageSize)
  const outputsJobFilter = useWatchlistsStore((s) => s.outputsJobFilter)
  const outputsRunFilter = useWatchlistsStore((s) => s.outputsRunFilter)
  const outputPreviewOpen = useWatchlistsStore((s) => s.outputPreviewOpen)
  const selectedOutputId = useWatchlistsStore((s) => s.selectedOutputId)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)

  // Store actions
  const setOutputsPage = useWatchlistsStore((s) => s.setOutputsPage)
  const setOutputsPageSize = useWatchlistsStore((s) => s.setOutputsPageSize)
  const setOutputsJobFilter = useWatchlistsStore((s) => s.setOutputsJobFilter)
  const setOutputsRunFilter = useWatchlistsStore((s) => s.setOutputsRunFilter)
  const setRunsJobFilter = useWatchlistsStore((s) => s.setRunsJobFilter)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const openOutputPreview = useWatchlistsStore((s) => s.openOutputPreview)
  const closeOutputPreview = useWatchlistsStore((s) => s.closeOutputPreview)
  const setRunsStatusFilter = useWatchlistsStore((s) => s.setRunsStatusFilter)

  const [regenOpen, setRegenOpen] = useState(false)
  const [regenOutput, setRegenOutput] = useState<WatchlistOutput | null>(null)
  const [selectedTemplate, setSelectedTemplate] = useState<string | null>(null)
  const [selectedTemplateVersion, setSelectedTemplateVersion] = useState<number | null>(null)
  const [customTitle, setCustomTitle] = useState("")
  const [regenLoading, setRegenLoading] = useState(false)
  const [outputsLiveAnnouncement, setOutputsLiveAnnouncement] = useState("")
  const createReportRef = useRef<HTMLButtonElement>(null)
  const [reportBuilderOpen, setReportBuilderOpen] = useState(false)
  const regenOutputIsAudio = useMemo(() => isAudioOutput(regenOutput), [regenOutput])
  const [deliveryStatusFilter, setDeliveryStatusFilter] = useState<string | null>(null)
  const [typeFilter, setTypeFilter] = useState<"all" | "written" | "audio">("all")
  const [searchQuery, setSearchQuery] = useState("")
  const [inlinePlayingOutputId, setInlinePlayingOutputId] = useState<number | null>(null)
  const [inlineLoadingOutputId, setInlineLoadingOutputId] = useState<number | null>(null)
  const inlineAudioRef = useRef<HTMLAudioElement | null>(null)
  const inlineAudioUrlsRef = useRef<Map<number, string>>(new Map())
  const normalizedDeliveryStatusFilter = normalizeDeliveryStatusValue(deliveryStatusFilter)
  const hasActiveOutputFilters = Boolean(
    outputsJobFilter || outputsRunFilter || normalizedDeliveryStatusFilter
  )
  const [showAdvancedFilters, setShowAdvancedFilters] = useState<boolean>(() => {
    const stored = readStoredDisclosureState(OUTPUTS_ADVANCED_FILTERS_STORAGE_KEY)
    return stored ?? hasActiveOutputFilters
  })
  const previousDeliverySnapshotRef = useRef<Map<number, string>>(new Map())
  const regenTriggerRef = useRef<HTMLElement | null>(null)
  const wasRegenOpenRef = useRef(false)
  const regenTemplateFieldId = "outputs-regenerate-template-field"
  const regenTemplateVersionFieldId = "outputs-regenerate-template-version-field"
  const regenTitleFieldId = "outputs-regenerate-title-field"

  const accountGeneration = useWatchlistsAccountGeneration()
  const invalidateWatchlists = useInvalidateWatchlists()
  const isCurrentAccount = useIsCurrentWatchlistsAccount()
  const { showUndoNotification } = useUndoNotification()
  const outputParams = {
    watchlist_id: selectedWatchlistId ?? undefined,
    job_id: outputsJobFilter || undefined,
    run_id: outputsRunFilter || undefined,
    delivery_status: normalizedDeliveryStatusFilter || undefined,
    page: outputsPage,
    size: outputsPageSize
  }
  const outputsQuery = useWatchlistsQuery("outputs", outputParams, ({ signal }) => fetchWatchlistOutputs(outputParams, signal))
  const outputs = Array.isArray(outputsQuery.data?.items) ? outputsQuery.data.items : EMPTY_OUTPUTS
  const outputsTotal = outputsQuery.data?.total ?? outputs.length
  const outputsLoading = outputsQuery.isFetching
  const jobsParams = { watchlist_id: selectedWatchlistId ?? undefined, page: 1, size: 200 }
  const { data: jobsPage } = useWatchlistsQuery("jobs", jobsParams, ({ signal }) => fetchWatchlistJobs(jobsParams, signal))
  const { data: watchlistsPage } = useWatchlistsQuery("containers", { page: 1, size: 100 }, ({ signal }) =>
    fetchWatchlists({ page: 1, size: 100 }, signal)
  )
  const [regenFailure, setRegenFailure] = useState<ReturnType<typeof reportFailure> | null>(null)
  const evidence = useWatchlistsQuery("output-evidence", regenOutput?.id,
    ({ signal }) => getWatchlistOutputEvidence(regenOutput!.id, signal),
    { enabled: regenOpen && !!regenOutput && !regenOutputIsAudio })
  const originals = evidence.isSuccess && !regenOutputIsAudio
    ? originalReportInputs(regenOutput, evidence.data)
    : null
  const templatesQuery = useWatchlistsQuery("templates", null, ({ signal }) => fetchWatchlistTemplates(signal), {
    enabled: regenOpen
  })
  const templates = templatesQuery.data?.items ?? EMPTY_TEMPLATES
  const templatesLoading = regenOpen && templatesQuery.isFetching
  const firstOutput = outputs[0]

  useEffect(() => {
    if (!firstOutput) return
    void trackWatchlistsOnboardingTelemetry({
      type: "first_output_succeeded",
      outputId: firstOutput.id,
      format: typeof firstOutput.format === "string" ? firstOutput.format : null
    })
  }, [firstOutput])

  useEffect(() => {
    if (!outputsQuery.error) return
    console.error("Failed to fetch outputs:", getSafeLogErrorMessage(outputsQuery.error))
    message.error(t("watchlists:outputs.fetchError", "Failed to load outputs"))
    setOutputsLiveAnnouncement(
      t("watchlists:outputs.live.loadError", "Reports refresh failed.")
    )
  }, [outputsQuery.error, t])

  const selectedTemplateVersionOptions = useMemo(() => {
    if (!selectedTemplate) return []
    const template = templates.find((entry) => entry.name === selectedTemplate)
    if (!template?.available_versions || !Array.isArray(template.available_versions)) return []
    return [...template.available_versions]
      .filter((value): value is number => Number.isInteger(value) && value > 0)
      .sort((a, b) => b - a)
      .map((value) => ({ label: `v${value}`, value }))
  }, [selectedTemplate, templates])

  useEffect(() => {
    if (regenOpen) {
      wasRegenOpenRef.current = true
      return
    }

    if (wasRegenOpenRef.current) {
      wasRegenOpenRef.current = false
      restoreFocusToElement(regenTriggerRef.current)
    }
  }, [regenOpen])

  useEffect(() => {
    if (hasActiveOutputFilters && !showAdvancedFilters) {
      setShowAdvancedFilters(true)
    }
  }, [hasActiveOutputFilters, showAdvancedFilters])

  useEffect(() => {
    persistDisclosureState(OUTPUTS_ADVANCED_FILTERS_STORAGE_KEY, showAdvancedFilters)
  }, [showAdvancedFilters])

  const getOutputAccessibleTitle = useCallback((output: WatchlistOutput) => {
    const title = typeof output.title === "string" ? output.title.trim() : ""
    return title.length > 0 ? title : `Output #${output.id}`
  }, [])

  const revokeAllInlineAudioUrls = useCallback(() => {
    inlineAudioRef.current?.pause()
    inlineAudioUrlsRef.current.forEach((url) => revokeWatchlistArtifactObjectUrl(url))
    inlineAudioUrlsRef.current.clear()
    setInlinePlayingOutputId(null)
    setInlineLoadingOutputId(null)
  }, [])

  useEffect(() => {
    return () => {
      revokeAllInlineAudioUrls()
    }
  }, [revokeAllInlineAudioUrls])

  useEffect(() => {
    previousDeliverySnapshotRef.current = new Map()
    setRegenOpen(false)
    setRegenOutput(null)
    setReportBuilderOpen(false)
    setOutputsLiveAnnouncement("")
    revokeAllInlineAudioUrls()
  }, [accountGeneration, revokeAllInlineAudioUrls, selectedWatchlistId])

  useEffect(() => {
    const outputItems = Array.isArray(outputs) ? outputs : []
    const nextSnapshot = new Map<number, string>()
    outputItems.forEach((output) => {
      nextSnapshot.set(output.id, normalizeDeliverySnapshot(output.metadata))
    })

    const changedOutputs = outputItems.filter((output) => {
      const previousSnapshot = previousDeliverySnapshotRef.current.get(output.id)
      const currentSnapshot = nextSnapshot.get(output.id)
      return Boolean(previousSnapshot) && previousSnapshot !== currentSnapshot
    })

    if (changedOutputs.length === 1) {
      setOutputsLiveAnnouncement(
        t("watchlists:outputs.live.deliveryChangedSingle", "Delivery status updated for {{title}}.", {
          title: getOutputAccessibleTitle(changedOutputs[0])
        })
      )
    } else if (changedOutputs.length > 1) {
      setOutputsLiveAnnouncement(
        t("watchlists:outputs.live.deliveryChangedMultiple", "Delivery status updated for {{count}} reports.", {
          count: changedOutputs.length
        })
      )
    }

    previousDeliverySnapshotRef.current = nextSnapshot
  }, [getOutputAccessibleTitle, outputs, t])

  // Get job name by ID
  const getJobName = useCallback(
    (jobId: number) => {
      const job = jobsPage?.items?.find((j) => j.id === jobId)
      return job?.name || `Monitor #${jobId}`
    },
    [jobsPage]
  )

  const activeOutputFilterSummary = useMemo(() => {
    const parts: string[] = []
    if (outputsJobFilter) {
      parts.push(
        t("watchlists:outputs.activeFiltersJob", "Monitor: {{name}}", {
          name: getJobName(Number(outputsJobFilter))
        })
      )
    }
    if (outputsRunFilter) {
      parts.push(
        t("watchlists:outputs.activeFiltersRun", "Run: #{{id}}", {
          id: outputsRunFilter
        })
      )
    }
    if (normalizedDeliveryStatusFilter) {
      parts.push(
        t("watchlists:outputs.activeFiltersDelivery", "Delivery: {{status}}", {
          status:
            normalizedDeliveryStatusFilter === DELIVERY_ISSUES_FILTER_VALUE
              ? t("watchlists:outputs.deliveryStatus.issues", "Issues")
              : getDeliveryStatusLabel(normalizedDeliveryStatusFilter)
        })
      )
    }
    return parts.join(" • ")
  }, [getJobName, normalizedDeliveryStatusFilter, outputsJobFilter, outputsRunFilter, t])

  const outputsWithDeliveryIssues = useMemo(
    () => outputs.filter((output) => hasOutputDeliveryIssue(output)),
    [outputs]
  )

  const filteredOutputs = useMemo(() => {
    const query = searchQuery.trim().toLowerCase()
    if (typeFilter === "all" && !query) return outputs
    return outputs.filter((output) => {
      const audio = isAudioOutput(output)
      if (typeFilter === "audio" && !audio) return false
      if (typeFilter === "written" && audio) return false
      if (!query) return true
      const title = (output.title || `Report #${output.id}`).toLowerCase()
      const monitor = getJobName(output.job_id).toLowerCase()
      const format = String(output.format || "").toLowerCase()
      const runRef = `#${output.run_id}`
      return (
        title.includes(query) ||
        monitor.includes(query) ||
        format.includes(query) ||
        runRef.includes(query)
      )
    })
  }, [getJobName, outputs, searchQuery, typeFilter])

  const handleDeleteOutput = useCallback(
    async (output: WatchlistOutput) => {
      if (!isCurrentAccount()) return
      const title = getOutputAccessibleTitle(output)
      try {
        const result = await deleteWatchlistOutput(output.id)
        void invalidateWatchlists("outputs", "overview")
        setOutputsLiveAnnouncement(
          t("watchlists:outputs.live.deleted", "Deleted {{title}}.", { title })
        )
        const undoDuration = Math.min(
          Math.max(Number(result?.restore_window_seconds || 15), 5),
          30
        )
        showUndoNotification({
          title: t("watchlists:outputs.deletedTitle", "Deleted {{title}}", { title }),
          description: t(
            "watchlists:outputs.deletedUndoDescription",
            "Undo restores this report to Reports."
          ),
          duration: undoDuration,
          onUndo: async () => {
            if (!isCurrentAccount()) return
            await restoreWatchlistOutput(output.id)
            await invalidateWatchlists("outputs", "overview")
          }
        })
      } catch (err) {
        console.error("Failed to delete output:", getSafeLogErrorMessage(err))
        message.error(t("watchlists:outputs.deleteError", "Failed to delete report"))
      }
    },
    [getOutputAccessibleTitle, invalidateWatchlists, isCurrentAccount, message, showUndoNotification, t]
  )

  const requestDeleteOutput = useCallback(
    (output: WatchlistOutput) => {
      const title = getOutputAccessibleTitle(output)
      modal.confirm({
        rootClassName: "watchlists-portal",
        title: t("watchlists:outputs.deleteConfirmTitle", "Delete report?"),
        content: t(
          "watchlists:outputs.deleteConfirmDescription",
          "\"{{title}}\" will be removed from Reports. You can undo right after deleting.",
          { title }
        ),
        okText: t("watchlists:outputs.delete", "Delete"),
        cancelText: t("common:cancel", "Cancel"),
        okButtonProps: { danger: true },
        onOk: () => handleDeleteOutput(output)
      })
    },
    [getOutputAccessibleTitle, handleDeleteOutput, modal, t]
  )

  const handleToggleInlineAudio = useCallback(
    async (output: WatchlistOutput) => {
      if (inlinePlayingOutputId === output.id) {
        inlineAudioRef.current?.pause()
        setInlinePlayingOutputId(null)
        return
      }
      if (inlineLoadingOutputId === output.id) return
      inlineAudioRef.current?.pause()
      setInlinePlayingOutputId(null)
      setInlineLoadingOutputId(output.id)
      try {
        let objectUrl = inlineAudioUrlsRef.current.get(output.id)
        if (!objectUrl) {
          const blob = await fetchWatchlistArtifactBlob(
            getWatchlistOutputDownloadPath(output.id),
            { mimeType: getOutputMimeType(output.format) }
          )
          objectUrl = createWatchlistArtifactObjectUrl(blob)
          inlineAudioUrlsRef.current.set(output.id, objectUrl)
        }
        const audio = inlineAudioRef.current
        if (!audio) return
        if (audio.src !== objectUrl) {
          audio.src = objectUrl
        }
        await audio.play()
        setInlinePlayingOutputId(output.id)
      } catch (err) {
        console.error("Failed to play inline audio output:", getSafeLogErrorMessage(err))
        message.error(
          t("watchlists:outputs.inlineAudioError", "Could not play audio inline. Open preview for details.")
        )
        setInlinePlayingOutputId(null)
      } finally {
        setInlineLoadingOutputId(null)
      }
    },
    [inlineLoadingOutputId, inlinePlayingOutputId, message, t]
  )

  const openFailedRuns = useCallback((jobId: number | null = null) => {
    setRunsStatusFilter("failed,partial")
    setRunsJobFilter(jobId)
    setActiveTab("runs")
  }, [setActiveTab, setRunsJobFilter, setRunsStatusFilter])

  const openOutputMonitor = useCallback((jobId: number) => {
    setActiveTab("jobs")
    openJobForm(jobId)
  }, [openJobForm, setActiveTab])

  const openOutputRun = useCallback((output: WatchlistOutput) => {
    setRunsJobFilter(output.job_id)
    setRunsStatusFilter(null)
    setActiveTab("runs")
    openRunDetail(output.run_id)
  }, [openRunDetail, setActiveTab, setRunsJobFilter, setRunsStatusFilter])

  const deliveryStatusFilterOptions = useMemo(
    () => [
      { label: t("watchlists:outputs.deliveryStatus.issues", "Issues (failed/partial)"), value: DELIVERY_ISSUES_FILTER_VALUE },
      { label: t("watchlists:outputs.deliveryStatus.failed", "Failed"), value: "failed" },
      { label: t("watchlists:outputs.deliveryStatus.partial", "Partial"), value: "partial" },
      { label: t("watchlists:outputs.deliveryStatus.pending", "Pending"), value: "pending" },
      { label: t("watchlists:outputs.deliveryStatus.sent", "Sent"), value: "sent" },
      { label: t("watchlists:outputs.deliveryStatus.stored", "Stored"), value: "stored" }
    ],
    [t]
  )

  // Handle download
  const handleDownload = async (output: WatchlistOutput) => {
    try {
      const mimeType = getOutputMimeType(output.format)
      const blob = isAudioOutput(output)
        ? new Blob([await downloadWatchlistOutputBinary(output.id)], { type: mimeType })
        : new Blob([await downloadWatchlistOutput(output.id)], { type: mimeType })
      const url = URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = `${output.title || `output-${output.id}`}.${getOutputFileExtension(output)}`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
      message.success(t("watchlists:outputs.downloaded", "Output downloaded"))
      setOutputsLiveAnnouncement(
        t("watchlists:outputs.live.downloaded", "Downloaded {{title}}.", {
          title: getOutputAccessibleTitle(output)
        })
      )
    } catch (err) {
      console.error("Failed to download output:", getSafeLogErrorMessage(err))
      message.error(t("watchlists:outputs.downloadError", "Failed to download output"))
      setOutputsLiveAnnouncement(
        t("watchlists:outputs.live.downloadError", "Failed to download {{title}}.", {
          title: getOutputAccessibleTitle(output)
        })
      )
    }
  }

  const openRegenerate = (output: WatchlistOutput) => {
    regenTriggerRef.current = getFocusableActiveElement()
    const outputIsAudio = isAudioOutput(output)
    setRegenFailure(null)
    setRegenOutput(output)
    setSelectedTemplate(outputIsAudio ? null : (getOutputTemplateName(output.metadata) || null))
    setSelectedTemplateVersion(outputIsAudio ? null : (getOutputTemplateVersion(output.metadata) || null))
    setCustomTitle(output.title || "")
    setRegenOpen(true)
  }

  const handleRegenerate = async () => {
    if (!regenOutput || !originals || regenFailure === "inputs" || regenLoading) return
    setRegenFailure(null)
    setRegenLoading(true)
    try {
      const regeneratePayload = buildRegenerateOutputRequest(regenOutput, {
        title: customTitle,
        templateName: selectedTemplate,
        templateVersion: selectedTemplateVersion,
        allowTemplateOverrides: !regenOutputIsAudio
      })
      await createWatchlistOutput({ ...regeneratePayload, ...originals, ...reportsOnly })
      message.success(t("watchlists:outputs.regenerated", "Report regenerated"))
      setOutputsLiveAnnouncement(
        t("watchlists:outputs.live.regenerated", "Regenerated {{title}}.", {
          title: getOutputAccessibleTitle(regenOutput)
        })
      )
      setRegenOpen(false)
      void invalidateWatchlists("outputs", "overview")
    } catch (err) {
      setRegenFailure(reportFailure(err))
      message.error(t("watchlists:outputs.regenerateError", "Failed to regenerate report"))
      setOutputsLiveAnnouncement(
        t("watchlists:outputs.live.regenerateError", "Failed to regenerate {{title}}.", {
          title: getOutputAccessibleTitle(regenOutput)
        })
      )
    } finally {
      setRegenLoading(false)
    }
  }

  const renderDeliveryStatusIcon = (status: string) => {
    const normalized = status.trim().toLowerCase()
    if (normalized === "sent" || normalized === "stored" || normalized === "success") {
      return <CheckCircle2 className="h-3.5 w-3.5" aria-hidden />
    }
    if (normalized === "partial" || normalized === "warning") {
      return <AlertTriangle className="h-3.5 w-3.5" aria-hidden />
    }
    if (normalized === "queued" || normalized === "pending" || normalized === "in_progress") {
      return <Clock3 className="h-3.5 w-3.5" aria-hidden />
    }
    if (normalized === "failed" || normalized === "error") {
      return <XCircle className="h-3.5 w-3.5" aria-hidden />
    }
    return <Clock3 className="h-3.5 w-3.5" aria-hidden />
  }

  // Get selected output for preview (fetch off-page output when deep-linked)
  const selectedOutputFromPage = selectedOutputId
    ? outputs.find((o) => o.id === selectedOutputId) ?? null
    : null
  const shouldFetchOffPageOutput =
    Boolean(outputPreviewOpen && selectedOutputId != null && !selectedOutputFromPage) &&
    typeof getWatchlistOutput === "function"
  const offPageOutputQuery = useWatchlistsQuery(
    "output-detail",
    { outputId: selectedOutputId },
    () => getWatchlistOutput(selectedOutputId!),
    { enabled: shouldFetchOffPageOutput }
  )
  const selectedOutput = selectedOutputFromPage ?? (shouldFetchOffPageOutput ? offPageOutputQuery.data ?? null : null)
  const selectedWatchlist = useMemo(
    () => watchlistsPage?.items?.find((watchlist) => watchlist.id === selectedWatchlistId) || null,
    [selectedWatchlistId, watchlistsPage]
  )

  const renderDeliveryPopoverContent = (deliveries: ReturnType<typeof getOutputDeliveryStatuses>) => (
    <div className="max-w-xs space-y-2" data-testid="watchlists-outputs-delivery-popover">
      <div className="text-xs font-medium text-text">
        {t("watchlists:outputs.deliveryOverflowTitle", "All delivery channels")}
      </div>
      <div className="space-y-1.5">
        {deliveries.map((delivery, index) => (
          <div
            key={`${delivery.channel}-${delivery.status}-all-${index}`}
            className="flex flex-col gap-0.5 text-xs"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-medium text-text">{delivery.channel}</span>
              <Badge variant={deliveryStatusToBadgeVariant(delivery.status)} size="sm">
                {getDeliveryStatusLabel(delivery.status)}
              </Badge>
            </div>
            {delivery.detail ? (
              <span className="text-text-muted">{delivery.detail}</span>
            ) : null}
          </div>
        ))}
      </div>
    </div>
  )

  // Table columns
  const allColumns: ColumnsType<WatchlistOutput> = [
    {
      title: t("watchlists:outputs.columns.title", "Title"),
      dataIndex: "title",
      key: "title",
      render: (title: string | null, record) => (
        <div className="space-y-1">
          <span className="inline-flex flex-wrap items-center gap-2">
            <span className="font-medium">{title || t("watchlists:outputs.untitled", "Report #{{id}}", { id: record.id })}</span>
            {!showAdvancedFilters && (
              <Badge variant={tagColorToBadgeVariant(getOutputArtifactTagColor(record))} size="sm">
                {getOutputArtifactLabel(record)}
              </Badge>
            )}
          </span>
          <div className="flex flex-wrap gap-2 text-xs text-text-muted">
            {getSourceCount(record.metadata) > 0 && (
              <span>
                {t("watchlists:reports.table.sourceCount", "{{count}} sources", {
                  count: getSourceCount(record.metadata)
                })}
              </span>
            )}
            {getAlertCount(record.metadata) > 0 && (
              <span>
                {t("watchlists:reports.table.alertCount", "{{count}} alerts", {
                  count: getAlertCount(record.metadata)
                })}
              </span>
            )}
            {getWeakEvidenceWarningCount(record.metadata) > 0 && (
              <span>
                {t("watchlists:reports.table.weakWarningCount", "{{count}} weak evidence warnings", {
                  count: getWeakEvidenceWarningCount(record.metadata)
                })}
              </span>
            )}
          </div>
        </div>
      )
    },
    {
      title: t("watchlists:outputs.columns.job", "Monitor"),
      key: "job",
      width: 150,
      ellipsis: true,
      render: (_, record) => (
        <Button
          type="link"
          size="small"
          className="px-0"
          onClick={() => openOutputMonitor(record.job_id)}
          data-testid={`watchlists-output-open-job-${record.id}`}
        >
          {getJobName(record.job_id)}
        </Button>
      )
    },
    {
      title: t("watchlists:outputs.columns.run", "Run"),
      dataIndex: "run_id",
      key: "run_id",
      width: 78,
      render: (runId: number, record) => (
        <Button
          type="link"
          size="small"
          className="px-0"
          onClick={() => openOutputRun(record)}
          data-testid={`watchlists-output-open-run-${record.id}`}
        >
          #{runId}
        </Button>
      )
    },
    {
      title: t("watchlists:outputs.columns.format", "Format"),
      dataIndex: "format",
      key: "format",
      width: 96,
      render: (_format: string, record) => (
        <Badge variant={tagColorToBadgeVariant(getOutputArtifactTagColor(record))} size="sm">
          {getOutputArtifactLabel(record)}
        </Badge>
      )
    },
    {
      title: t("watchlists:outputs.columns.created", "Created"),
      dataIndex: "created_at",
      key: "created_at",
      width: 120,
      render: (date: string) => (
        <span className="text-sm text-text-muted">
          {formatRelativeTime(date, t)}
        </span>
      )
    },
    {
      title: t("watchlists:outputs.columns.delivery", "Delivery"),
      key: "delivery",
      width: 165,
      render: (_, record) => {
        const deliveries = getOutputDeliveryStatuses(record.metadata)
        if (deliveries.length === 0) {
          return <span className="text-text-subtle">-</span>
        }
        const disclosure = buildDeliveryDisclosureSummary(deliveries, {
          maxVisible: showAdvancedFilters ? deliveries.length : 1
        })
        return (
          <Space size={[4, 4]} wrap>
            {disclosure.visible.map((delivery, index) => (
              <Tooltip key={`${delivery.channel}-${delivery.status}-${index}`} title={delivery.detail}>
                <Badge variant={deliveryStatusToBadgeVariant(delivery.status)} size="sm">
                  <span className="inline-flex items-center gap-1">
                    {renderDeliveryStatusIcon(delivery.status)}
                    <span>
                      {delivery.channel} {getDeliveryStatusLabel(delivery.status)}
                    </span>
                  </span>
                </Badge>
              </Tooltip>
            ))}
            {disclosure.hidden.length > 0 && (
              Popover ? (
                <Popover
                  trigger="click"
                  content={renderDeliveryPopoverContent(deliveries)}
                >
                  <Button
                    type="link"
                    size="small"
                    className="px-0"
                    data-testid={`watchlists-output-delivery-more-${record.id}`}
                    aria-label={t("watchlists:outputs.deliveryOverflowAria", "Show additional delivery statuses")}
                  >
                    {t("watchlists:outputs.deliveryOverflowCount", "+{{count}} more", {
                      count: disclosure.hidden.length
                    })}
                  </Button>
                </Popover>
              ) : (
                <Button
                  type="link"
                  size="small"
                  className="px-0"
                  data-testid={`watchlists-output-delivery-more-${record.id}`}
                  aria-label={t("watchlists:outputs.deliveryOverflowAria", "Show additional delivery statuses")}
                >
                  {t("watchlists:outputs.deliveryOverflowCount", "+{{count}} more", {
                    count: disclosure.hidden.length
                  })}
                </Button>
              )
            )}
          </Space>
        )
      }
    },
    {
      title: t("watchlists:outputs.columns.readiness", "Readiness"),
      key: "readiness",
      width: 150,
      render: (_, record) => {
        const readiness = getOutputReportReadiness(record.metadata)
        return (
          <Space size={[4, 4]} wrap>
            <Badge variant={tagColorToBadgeVariant(getReadinessTagColor(readiness.state))} size="sm">
              {getReadinessLabel(readiness.state, outputMetadataLabels)}
            </Badge>
            {getOutputReportSnapshotAvailable(record.metadata) ? (
              <Tooltip title={t("watchlists:reports.evidence.snapshotAvailable", "Immutable evidence snapshot is available")}>
                <Badge variant="info" size="sm">
                  <span className="inline-flex items-center gap-1">
                    <FileText className="h-3.5 w-3.5" aria-hidden />
                    {t("watchlists:reports.evidence.title", "Evidence snapshot")}
                  </span>
                </Badge>
              </Tooltip>
            ) : null}
          </Space>
        )
      }
    },
    {
      title: t("watchlists:outputs.columns.expires", "Expires"),
      dataIndex: "expires_at",
      key: "expires_at",
      width: 150,
      render: (date: string | null, record) => {
        if (record.expired) {
          return <Badge variant="danger" size="sm">Expired</Badge>
        }
        if (!date) {
          return <span className="text-text-subtle">Never</span>
        }
        return (
          <span className="text-sm text-text-muted">
            {formatRelativeTime(date, t)}
          </span>
        )
      }
    },
    {
      title: t("watchlists:outputs.columns.actions", "Actions"),
      key: "actions",
      width: 136,
      align: "center",
      render: (_, record) => {
        const audioRow = isAudioOutput(record)
        const isPlayingRow = inlinePlayingOutputId === record.id
        const isLoadingRow = inlineLoadingOutputId === record.id
        const title = getOutputAccessibleTitle(record)
        return (
        <Space size="small">
          {audioRow && (
            <Tooltip
              title={
                isPlayingRow
                  ? t("watchlists:overview.latest.playback.pause", "Pause")
                  : t("watchlists:overview.latest.playback.play", "Play")
              }
            >
              <Button
                type="text"
                size="small"
                loading={isLoadingRow}
                data-testid={`watchlists-output-inline-play-${record.id}`}
                aria-label={
                  isPlayingRow
                    ? t("watchlists:overview.latest.playback.pauseAria", "Pause {{name}}", {
                        name: title
                      })
                    : t("watchlists:overview.latest.playback.playAria", "Play {{name}}", {
                        name: title
                      })
                }
                icon={isPlayingRow ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                onClick={() => void handleToggleInlineAudio(record)}
              />
            </Tooltip>
          )}
          <Tooltip title={t("watchlists:outputs.preview", "Preview")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:outputs.previewAria", "Preview {{title}}", { title })}
              icon={<Eye className="h-4 w-4" />}
              onClick={() => openOutputPreview(record.id)}
            />
          </Tooltip>
          <Tooltip title={t("watchlists:outputs.download", "Download")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:outputs.downloadAria", "Download {{title}}", { title })}
              icon={<Download className="h-4 w-4" />}
              onClick={() => handleDownload(record)}
            />
          </Tooltip>
          <Tooltip title={t("watchlists:outputs.regenerate", "Regenerate")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:outputs.regenerateAria", "Regenerate {{title}}", { title })}
              icon={<RotateCcw className="h-4 w-4" />}
              onClick={() => openRegenerate(record)}
            />
          </Tooltip>
          <Tooltip title={t("watchlists:outputs.delete", "Delete")}>
            <Button
              type="text"
              size="small"
              danger
              data-testid={`watchlists-output-delete-${record.id}`}
              aria-label={t("watchlists:outputs.deleteAria", "Delete {{title}}", { title })}
              icon={<Trash2 className="h-4 w-4" />}
              onClick={() => requestDeleteOutput(record)}
            />
          </Tooltip>
        </Space>
        )
      }
    }
  ]
  const resolveColumnKey = (column: ColumnsType<WatchlistOutput>[number]): string => {
    if (column.key != null) return String(column.key)
    if ("dataIndex" in column && column.dataIndex != null) {
      return Array.isArray(column.dataIndex)
        ? column.dataIndex.map((entry) => String(entry)).join(".")
        : String(column.dataIndex)
    }
    return ""
  }
  const defaultColumnKeys = new Set(["title", "job", "run_id", "created_at", "delivery", "readiness", "actions"])
  const columns = showAdvancedFilters
    ? allColumns
    : allColumns.filter((column) => defaultColumnKeys.has(resolveColumnKey(column)))

  const hasAnyOutputFilter = Boolean(
    searchQuery.trim() ||
      typeFilter !== "all" ||
      outputsJobFilter != null ||
      outputsRunFilter != null ||
      normalizedDeliveryStatusFilter
  )

  const clearAllOutputFilters = useCallback(() => {
    setSearchQuery("")
    setTypeFilter("all")
    setOutputsJobFilter(null)
    setOutputsRunFilter(null)
    setDeliveryStatusFilter(null)
    setOutputsPage(1)
  }, [setOutputsJobFilter, setOutputsPage, setOutputsRunFilter])

  const renderOutputsEmptyState = () => (
    <div className="space-y-2.5 py-6 text-center" data-testid="watchlists-outputs-empty">
      <p className="m-0 text-sm text-text-muted">
        {hasAnyOutputFilter
          ? t("watchlists:outputs.emptyFiltered", "No reports match your current filters.")
          : t("watchlists:outputs.empty", "No reports yet. Run a monitor or build a report from your Updates.")}
      </p>
      <div className="flex flex-wrap items-center justify-center gap-2">
        {hasAnyOutputFilter ? (
          <Button size="small" onClick={clearAllOutputFilters}>
            {t("watchlists:jobs.clearFilters", "Clear filters")}
          </Button>
        ) : (
          <>
            <Button
              type="primary"
              size="small"
              onClick={() => setReportBuilderOpen(true)}
            >
              {t("watchlists:reports.builder.open", "Create report")}
            </Button>
            <Button
              size="small"
              onClick={() => setActiveTab("jobs")}
            >
              {t("watchlists:overview.openMonitors", "Open Monitors")}
            </Button>
          </>
        )}
      </div>
    </div>
  )

  const renderConstrainedOutputList = () => {
    const totalPages = Math.max(1, Math.ceil(outputsTotal / Math.max(1, outputsPageSize)))
    return (
    <div className="space-y-3" data-testid="watchlists-outputs-constrained-list">
      {!outputsLoading && filteredOutputs.length === 0 ? (
        <div className="rounded-lg border border-border bg-surface p-3">
          {renderOutputsEmptyState()}
        </div>
      ) : null}
      {filteredOutputs.map((output) => {
        const deliveries = getOutputDeliveryStatuses(output.metadata)
        const deliveryDisclosure = buildDeliveryDisclosureSummary(deliveries, {
          maxVisible: showAdvancedFilters ? deliveries.length : 2
        })
        const readiness = getOutputReportReadiness(output.metadata)
        return (
          <article
            key={output.id}
            className="rounded-lg border border-border bg-surface p-3"
            data-testid={`watchlists-output-card-${output.id}`}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium text-text">{output.title || `Output #${output.id}`}</span>
                  <Badge variant={tagColorToBadgeVariant(getOutputArtifactTagColor(output))} size="sm">
                    {getOutputArtifactLabel(output)}
                  </Badge>
                </div>
                <div className="flex flex-wrap gap-2 text-xs text-text-muted">
                  <span>
                    {t("watchlists:reports.table.sourceCount", "{{count}} sources", {
                      count: getSourceCount(output.metadata)
                    })}
                  </span>
                  <span>
                    {t("watchlists:reports.table.alertCount", "{{count}} alerts", {
                      count: getAlertCount(output.metadata)
                    })}
                  </span>
                  {getWeakEvidenceWarningCount(output.metadata) > 0 && (
                    <span>
                      {t("watchlists:reports.table.weakWarningCount", "{{count}} weak evidence warnings", {
                        count: getWeakEvidenceWarningCount(output.metadata)
                      })}
                    </span>
                  )}
                </div>
              </div>
              <span className="shrink-0 text-xs text-text-muted">
                #{output.id}
              </span>
            </div>

            <div className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:outputs.columns.job", "Monitor")}
                </div>
                <Button
                  type="link"
                  size="small"
                  className="px-0"
                  onClick={() => openOutputMonitor(output.job_id)}
                  data-testid={`watchlists-output-open-job-${output.id}`}
                >
                  {getJobName(output.job_id)}
                </Button>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:outputs.columns.run", "Run")}
                </div>
                <Button
                  type="link"
                  size="small"
                  className="px-0"
                  onClick={() => openOutputRun(output)}
                  data-testid={`watchlists-output-open-run-${output.id}`}
                >
                  #{output.run_id}
                </Button>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:outputs.columns.created", "Created")}
                </div>
                <span className="text-text-muted">{formatRelativeTime(output.created_at, t)}</span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:outputs.columns.expires", "Expires")}
                </div>
                {output.expired ? (
                  <Badge variant="danger" size="sm">{t("watchlists:outputs.expired", "Expired")}</Badge>
                ) : output.expires_at ? (
                  <span className="text-text-muted">{formatRelativeTime(output.expires_at, t)}</span>
                ) : (
                  <span className="text-text-muted">{t("watchlists:outputs.never", "Never")}</span>
                )}
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:outputs.columns.delivery", "Delivery")}
                </div>
                {deliveries.length === 0 ? (
                  <span className="text-text-subtle">-</span>
                ) : (
                  <div className="flex flex-wrap gap-1">
                    {deliveryDisclosure.visible.map((delivery, index) => (
                      <Badge key={`${delivery.channel}-${delivery.status}-${index}`} variant={deliveryStatusToBadgeVariant(delivery.status)} size="sm">
                        <span className="inline-flex items-center gap-1">
                          {renderDeliveryStatusIcon(delivery.status)}
                          <span>
                            {delivery.channel} {getDeliveryStatusLabel(delivery.status)}
                          </span>
                        </span>
                      </Badge>
                    ))}
                    {deliveryDisclosure.hidden.length > 0 && (
                      Popover ? (
                        <Popover
                          trigger="click"
                          content={renderDeliveryPopoverContent(deliveries)}
                        >
                          <Button
                            type="link"
                            size="small"
                            className="min-h-11 px-1"
                            aria-label={t("watchlists:outputs.deliveryOverflowAria", "Show additional delivery statuses")}
                          >
                            {t("watchlists:outputs.deliveryOverflowCount", "+{{count}} more", {
                              count: deliveryDisclosure.hidden.length
                            })}
                          </Button>
                        </Popover>
                      ) : (
                        <Badge variant="secondary" size="sm">
                          {t("watchlists:outputs.deliveryOverflowCount", "+{{count}} more", {
                            count: deliveryDisclosure.hidden.length
                          })}
                        </Badge>
                      )
                    )}
                  </div>
                )}
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:outputs.columns.readiness", "Readiness")}
                </div>
                <div className="flex flex-wrap gap-1">
                  <Badge variant={tagColorToBadgeVariant(getReadinessTagColor(readiness.state))} size="sm">
                    {getReadinessLabel(readiness.state, outputMetadataLabels)}
                  </Badge>
                  {getOutputReportSnapshotAvailable(output.metadata) ? (
                    <Badge variant="info" size="sm">
                      <span className="inline-flex items-center gap-1">
                        <FileText className="h-3.5 w-3.5" aria-hidden />
                        {t("watchlists:reports.evidence.title", "Evidence snapshot")}
                      </span>
                    </Badge>
                  ) : null}
                </div>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap justify-end gap-2">
              {isAudioOutput(output) && (
                <Button
                  type="text"
                  size="small"
                  className="min-h-11 min-w-11"
                  loading={inlineLoadingOutputId === output.id}
                  data-testid={`watchlists-output-inline-play-${output.id}`}
                  aria-label={
                    inlinePlayingOutputId === output.id
                      ? t("watchlists:overview.latest.playback.pauseAria", "Pause {{name}}", {
                          name: getOutputAccessibleTitle(output)
                        })
                      : t("watchlists:overview.latest.playback.playAria", "Play {{name}}", {
                          name: getOutputAccessibleTitle(output)
                        })
                  }
                  icon={inlinePlayingOutputId === output.id ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                  onClick={() => void handleToggleInlineAudio(output)}
                />
              )}
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:outputs.previewAria", "Preview {{title}}", {
                  title: getOutputAccessibleTitle(output)
                })}
                icon={<Eye className="h-4 w-4" />}
                onClick={() => openOutputPreview(output.id)}
              />
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:outputs.downloadAria", "Download {{title}}", {
                  title: getOutputAccessibleTitle(output)
                })}
                icon={<Download className="h-4 w-4" />}
                onClick={() => handleDownload(output)}
              />
              <Button
                type="text"
                size="small"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:outputs.regenerateAria", "Regenerate {{title}}", {
                  title: getOutputAccessibleTitle(output)
                })}
                icon={<RotateCcw className="h-4 w-4" />}
                onClick={() => openRegenerate(output)}
              />
              <Button
                type="text"
                size="small"
                danger
                className="min-h-11 min-w-11"
                data-testid={`watchlists-output-delete-${output.id}`}
                aria-label={t("watchlists:outputs.deleteAria", "Delete {{title}}", {
                  title: getOutputAccessibleTitle(output)
                })}
                icon={<Trash2 className="h-4 w-4" />}
                onClick={() => requestDeleteOutput(output)}
              />
            </div>
          </article>
        )
      })}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <div className="text-xs text-text-subtle">
          {t("watchlists:outputs.totalItems", "{{total}} reports", {
            total: outputsTotal,
            count: outputsTotal
          })}
        </div>
        {totalPages > 1 && (
          <div
            className="flex items-center gap-2"
            data-testid="watchlists-outputs-constrained-pagination"
          >
            <Button
              size="small"
              className="min-h-11"
              disabled={outputsPage <= 1}
              onClick={() => setOutputsPage(Math.max(1, outputsPage - 1))}
            >
              {t("common:previous", "Previous")}
            </Button>
            <span className="text-xs text-text-muted tabular-nums">
              {t("watchlists:outputs.pageIndicator", "Page {{page}} of {{total}}", {
                page: outputsPage,
                total: totalPages
              })}
            </span>
            <Button
              size="small"
              className="min-h-11"
              disabled={outputsPage >= totalPages}
              onClick={() => setOutputsPage(Math.min(totalPages, outputsPage + 1))}
            >
              {t("common:next", "Next")}
            </Button>
          </div>
        )}
      </div>
    </div>
    )
  }

  return (
    <div className="space-y-4">
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="sr-only"
        data-testid="watchlists-outputs-live-region"
      >
        {outputsLiveAnnouncement}
      </div>

      <audio
        ref={inlineAudioRef}
        className="hidden"
        onEnded={() => setInlinePlayingOutputId(null)}
        onPause={() => setInlinePlayingOutputId(null)}
      />

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <Input
            data-testid="watchlists-outputs-search"
            aria-label={t("watchlists:outputs.searchAria", "Search reports")}
            placeholder={t("watchlists:outputs.searchPlaceholder", "Search reports...")}
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            allowClear
            className="w-48"
          />
          <div
            role="group"
            aria-label={t("watchlists:outputs.typeFilterAria", "Filter by report type")}
            data-testid="watchlists-outputs-type-filter"
            className="inline-flex rounded-md border border-border bg-surface p-0.5"
          >
            {(
              [
                ["all", t("watchlists:outputs.typeFilter.all", "All")],
                ["written", t("watchlists:outputs.typeFilter.written", "Written")],
                ["audio", t("watchlists:outputs.typeFilter.audio", "Audio")]
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                aria-pressed={typeFilter === value}
                data-testid={`watchlists-outputs-type-${value}`}
                onClick={() => setTypeFilter(value)}
                className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                  typeFilter === value
                    ? "bg-primary/15 text-primary"
                    : "text-text-muted hover:text-text"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <Button
            aria-expanded={showAdvancedFilters}
            size="small"
            data-testid="watchlists-outputs-advanced-toggle"
            onClick={() => setShowAdvancedFilters((prev) => !prev)}
          >
            {showAdvancedFilters
              ? t("watchlists:outputs.hideAdvancedFilters", "Hide advanced filters")
              : t("watchlists:outputs.showAdvancedFilters", "Show advanced filters")}
          </Button>
          {!showAdvancedFilters && hasActiveOutputFilters && (
            <>
              <span className="text-sm text-text-muted" data-testid="watchlists-outputs-active-filters-summary">
                {t("watchlists:outputs.activeFilters", "Active filters")}: {activeOutputFilterSummary}
              </span>
              <Button
                size="small"
                type="text"
                onClick={() => {
                  setOutputsJobFilter(null)
                  setOutputsRunFilter(null)
                  setDeliveryStatusFilter(null)
                  setOutputsPage(1)
                }}
              >
                {t("common:clear", "Clear")}
              </Button>
            </>
          )}
          {showAdvancedFilters && (
            <Select
              data-testid="watchlists-outputs-job-filter"
              aria-label={t("watchlists:outputs.filterByJob", "Filter by monitor")}
              placeholder={t("watchlists:outputs.filterByJob", "Filter by monitor")}
              value={outputsJobFilter}
              onChange={setOutputsJobFilter}
              allowClear
              className="w-44"
              options={(jobsPage?.items ?? []).map((j) => ({
                label: j.name,
                value: j.id
              }))}
            />
          )}
          {showAdvancedFilters && (
            <InputNumber
              data-testid="watchlists-outputs-run-filter"
              aria-label={t("watchlists:outputs.filterByRun", "Filter by run ID")}
              placeholder={t("watchlists:outputs.filterByRun", "Filter by run ID")}
              value={outputsRunFilter ?? undefined}
              onChange={(value) =>
                setOutputsRunFilter(
                  typeof value === "number" && Number.isInteger(value) && value > 0
                    ? value
                    : null
                )
              }
              min={1}
              precision={0}
              style={{ width: 176 }}
              className="!w-44"
            />
          )}
          {showAdvancedFilters && (
            <Select
              data-testid="watchlists-outputs-delivery-filter"
              aria-label={t("watchlists:outputs.filterByDelivery", "Filter by delivery status")}
              placeholder={t("watchlists:outputs.filterByDelivery", "Filter by delivery status")}
              value={normalizedDeliveryStatusFilter || null}
              onChange={(value) => {
                setDeliveryStatusFilter(typeof value === "string" ? value : null)
                setOutputsPage(1)
              }}
              allowClear
              className="w-52"
              options={deliveryStatusFilterOptions}
            />
          )}
        </div>
        <div className="flex flex-wrap gap-2">
          <Button
            icon={<RefreshCw className="h-4 w-4" />}
            onClick={() => void outputsQuery.refetch()}
            loading={outputsLoading}
          >
            {t("common:refresh", "Refresh")}
          </Button>
          <Button
            type="primary"
            icon={<PlusCircle className="h-4 w-4" />}
            ref={createReportRef}
            onClick={() => replacementReport ? setActiveTab("items") : setReportBuilderOpen(true)}
          >
            {replacementReport
              ? t("watchlists:outputs.reselect", "Select updates")
              : t("watchlists:reports.builder.createReport", "Create report")}
          </Button>
        </div>
      </div>

      {replacementReport && (
        <ReplacementReportNotice title={replacementReport} onCancel={() => setReplacementReport(null)} />
      )}

      {/* Description */}
      <div className="text-sm text-text-muted">
        {t("watchlists:outputs.description", "Generated briefings and reports from your watchlist monitors.")}
      </div>

      {outputsWithDeliveryIssues.length > 0 && (
        <Alert
          variant="warning"
          data-testid="watchlists-outputs-delivery-issues-banner"
          title={t(
            "watchlists:outputs.deliveryIssuesBannerTitle",
            "Delivery issues detected in {{count}} reports.",
            {
              count: outputsWithDeliveryIssues.length
            }
          )}
        >
          <div className="space-y-2">
            <p className="m-0">
              {t(
                "watchlists:outputs.deliveryIssuesBannerDescription",
                "Review failed or partial deliveries and open Activity to investigate monitor/run failures."
              )}
            </p>
            <Space size={8} wrap>
              <Button
                size="small"
                data-testid="watchlists-outputs-banner-show-failed"
                onClick={() => {
                  setShowAdvancedFilters(true)
                  setDeliveryStatusFilter(DELIVERY_ISSUES_FILTER_VALUE)
                  setOutputsPage(1)
                }}
              >
                {t("watchlists:outputs.deliveryIssuesShowIssues", "Show issues")}
              </Button>
              <Button
                size="small"
                type="link"
                data-testid="watchlists-outputs-banner-open-runs"
                onClick={() => openFailedRuns(null)}
              >
                {t("watchlists:outputs.deliveryIssuesOpenActivity", "Open Activity")}
              </Button>
            </Space>
          </div>
        </Alert>
      )}

      {outputsQuery.isError && (
        <Alert
          variant="error"
          title={t("watchlists:outputs.fetchError", "Failed to load reports")}
          action={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void outputsQuery.refetch(),
            loading: outputsLoading
          }}
        />
      )}

      {isConstrained ? (
        renderConstrainedOutputList()
      ) : (
        <div className="overflow-x-auto">
          <Table
            dataSource={filteredOutputs}
            columns={columns}
            rowKey="id"
            aria-label={t("watchlists:outputs.tableAria", "Reports table")}
            loading={outputsLoading}
            pagination={{
              current: outputsPage,
              pageSize: outputsPageSize,
              total: typeFilter === "all" && !searchQuery.trim() ? outputsTotal : filteredOutputs.length,
              showSizeChanger: true,
              showTotal: (total) =>
                t("watchlists:outputs.totalItems", "{{total}} reports", { total, count: total }),
              onChange: (page, pageSize) => {
                setOutputsPage(page)
                if (pageSize !== outputsPageSize) {
                  setOutputsPageSize(pageSize)
                }
              }
            }}
            size="middle"
            scroll={{ x: "max-content" }}
            locale={{ emptyText: renderOutputsEmptyState() }}
          />
        </div>
      )}

      {/* Output Preview Drawer */}
      <OutputPreviewDrawer
        output={selectedOutput}
        returnFocusRef={createReportRef}
        open={outputPreviewOpen}
        onClose={closeOutputPreview}
      />

      {reportBuilderOpen && (
        <ReportBuilderDrawer
          open={reportBuilderOpen}
          selectedWatchlist={selectedWatchlist}
          scopeId={selectedWatchlistId ?? undefined}
          defaultRunId={outputsRunFilter}
          checkedItems={reportSelection?.generation === accountGeneration ? reportSelection.items : undefined}
          onClose={() => setReportBuilderOpen(false)}
          onOpenUpdates={() => {
            setReportBuilderOpen(false)
            setActiveTab("items")
          }}
          onCreated={(created) => {
            setReportBuilderOpen(false)
            openOutputPreview(created.id)
            void invalidateWatchlists("outputs", "overview")
          }}
        />
      )}

      <Modal
        rootClassName="watchlists-portal"
        title={t("watchlists:outputs.regenerateTitle", "Regenerate Report")}
        open={regenOpen}
        onCancel={() => !regenLoading && setRegenOpen(false)}
        okButtonProps={{ disabled: !originals || regenFailure === "inputs" }}
        onOk={handleRegenerate}
        okText={t("watchlists:outputs.regenerate", "Regenerate")}
        cancelText={t("common:cancel", "Cancel")}
        confirmLoading={regenLoading}
      >
        <div className="space-y-3">
          {regenOutputIsAudio ? (
            <div role="status">
              <p>{t("watchlists:outputs.audioRetry", "Open Activity to inspect the original audio stage and retry it when available.")}</p>
              <Button onClick={() => {
                setRegenOpen(false)
                if (regenOutput) openOutputRun(regenOutput)
              }}>{t("watchlists:outputs.openActivity", "Open Activity")}</Button>
            </div>
          ) : evidence.isLoading ? (
            <p role="status">{t("watchlists:outputs.loadingOriginals", "Checking original inputs…")}</p>
          ) : !originals || regenFailure === "inputs" ? (
            <div role="alert">
              <p>{t("watchlists:outputs.missingOriginals", "Original inputs unavailable. Select updates again to create a new report.")}</p>
              <Button onClick={() => {
                setRegenOpen(false)
                setReplacementReport(regenOutput?.title || t("watchlists:outputs.untitledReplacement", "Untitled report"))
                setActiveTab("items")
              }}>{t("watchlists:outputs.reselect", "Select updates")}</Button>
            </div>
          ) : (
            <div role="status">
              <p>{t("watchlists:outputs.sameInputs", "{{count}} original updates · No additions or removals · {{format}} · Template version {{version}}", {
                count: originals.item_ids.length, format: originals.format, version: selectedTemplateVersion ?? t("watchlists:outputs.latest", "latest/default")
              })}</p>
              <p>{t("watchlists:outputs.revision", "The new report keeps these articles. Review status and wording may change. The original report stays unchanged.")}</p>
              <p>{t("watchlists:reports.only", "Save to Reports only. Email, Chatbook and audio are off.")}</p>
            </div>
          )}
          {regenFailure === "template" && <p role="alert">{t("watchlists:reports.templateMissing", "Template unavailable. Choose another template or restore the selected version.")}</p>}
          {regenFailure === "unknown" && <p role="alert">{t("watchlists:reports.uncertain", "Generation could not be confirmed. Check Reports before retrying.")}</p>}
          {!regenOutputIsAudio && (
            <>
              <div>
                <label className="text-xs font-medium text-text-muted mb-1 block" htmlFor={regenTemplateFieldId}>
                  {t("watchlists:outputs.templateLabel", "Template")}
                </label>
                <Select
                  id={regenTemplateFieldId}
                  data-testid="outputs-regenerate-template"
                  value={selectedTemplate ?? undefined}
                  onChange={(value) => {
                    const nextTemplate = value ?? null
                    if (nextTemplate !== selectedTemplate) {
                      setSelectedTemplateVersion(null)
                    }
                    setSelectedTemplate(nextTemplate)
                  }}
                  placeholder={t("watchlists:outputs.templatePlaceholder", "Select a template")}
                  options={templates.map((template) => ({
                    label: getTemplateDisplay(template, t).name,
                    value: template.name
                  }))}
                  loading={templatesLoading}
                  allowClear
                  className="w-full"
                />
              </div>
              <div>
                <label className="text-xs font-medium text-text-muted mb-1 block" htmlFor={regenTemplateVersionFieldId}>
                  {t("watchlists:outputs.templateVersionLabel", "Template version")}
                </label>
                {selectedTemplateVersionOptions.length > 0 ? (
                  <Select
                    id={regenTemplateVersionFieldId}
                    data-testid="outputs-regenerate-template-version-select"
                    value={selectedTemplateVersion ?? undefined}
                    onChange={(value) =>
                      setSelectedTemplateVersion(typeof value === "number" ? value : null)
                    }
                    placeholder={t("watchlists:outputs.templateVersionPlaceholder", "Latest/default")}
                    options={selectedTemplateVersionOptions}
                    disabled={!selectedTemplate}
                    allowClear
                    className="w-full"
                  />
                ) : (
                  <InputNumber
                    id={regenTemplateVersionFieldId}
                    data-testid="outputs-regenerate-template-version-input"
                    value={selectedTemplateVersion ?? undefined}
                    min={1}
                    precision={0}
                    onChange={(value) =>
                      setSelectedTemplateVersion(
                        typeof value === "number" && Number.isInteger(value) && value > 0 ? value : null
                      )
                    }
                    disabled={!selectedTemplate}
                    placeholder={t("watchlists:outputs.templateVersionPlaceholder", "Latest/default")}
                    className="w-full"
                  />
                )}
              </div>
            </>
          )}
          <div>
            <label className="text-xs font-medium text-text-muted mb-1 block" htmlFor={regenTitleFieldId}>
              {t("watchlists:outputs.titleLabel", "Title")}
            </label>
            <Input
              id={regenTitleFieldId}
              value={customTitle}
              onChange={(e) => setCustomTitle(e.target.value)}
              placeholder={t("watchlists:outputs.titlePlaceholder", "Optional title override")}
            />
          </div>
        </div>
      </Modal>
    </div>
  )
}
