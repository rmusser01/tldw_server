import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Descriptions,
  Drawer,
  Empty,
  Pagination,
  Popconfirm,
  Spin,
  Switch,
  Table,
  Tabs,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import type { ColumnsType } from "antd/es/table"
import { Copy, Download } from "lucide-react"
import { useTranslation } from "react-i18next"
import { LOADING_STATE_LABEL } from "@/design-system"
import { Alert, Badge } from "@/components/ui/primitives"
import { tagColorToBadgeVariant } from "../shared/StatusTag"
import { RecoveryCallout, type RecoveryState } from "@/components/ui/state"
import {
  useCancelWatchlistsQuery,
  useInvalidateWatchlists,
  useIsCurrentWatchlistsAccount,
  useRefreshWatchlistsQuery,
  useSetWatchlistsQueryData,
  useWatchlistsAccountGeneration,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import { useWatchlistsStore } from "@/store/watchlists"
import {
  cancelWatchlistRun,
  exportRunTalliesCsv,
  fetchWatchlistOutputs,
  fetchWatchlistSources,
  fetchScrapedItems,
  getWatchlistRunBriefing,
  getWatchlistRunDiagnostics,
  getWatchlistRunAudio,
  getRunDetails,
  retryWatchlistBriefingStage,
  triggerWatchlistRun,
  updateScrapedItem,
  updateWatchlistSource
} from "@/services/watchlists"
import {
  createWatchlistArtifactObjectUrl,
  fetchWatchlistArtifactBlob,
  revokeWatchlistArtifactObjectUrl
} from "@/services/watchlists-artifacts"
import {
  buildWatchlistsRunWebSocketConnection,
  parseWatchlistsRunStreamPayload
} from "@/services/watchlists-stream"
import { isHostedTldwDeployment } from "@/services/tldw/deployment-mode"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type {
  PaginatedResponse,
  RunDetailResponse,
  RunStatsValue,
  RunStatus,
  ScrapedItem,
  WatchlistBriefingProjection,
  WatchlistBriefingRetryStage,
  WatchlistRunAudioStatus
} from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { StatusTag } from "../shared"
import { isWatchlistRunActive, isWatchlistRunTerminal } from "../shared/runStatus"
import { stripHtmlToText } from "../ItemsTab/items-utils"
import { mapWatchlistsError } from "../shared/watchlists-error"
import { classifyRunFailure, getRunFailureHint } from "./run-notifications"
import { RunSourceResults } from "./RunSourceResults"
import { usePatchRunLists } from "./usePatchRunLists"
import {
  type AudioArtifactSummary,
  createOutputMetadataLabels,
  getAudioStatusSummary
} from "../OutputsTab/outputMetadata"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"

interface RunDetailDrawerProps {
  runId: number | null
  /** Resolves a monitor id to its name for the drawer heading. */
  getMonitorName?: (jobId: number) => string
  open: boolean
  onClose: () => void
}

type StreamConnectionState =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "disconnected"
  | "error"

const SOURCE_LOOKUP_LIMIT = 200
const RUN_DETAILS_POLL_INTERVAL_MS = 5_000
const CANCELLATION_REFRESH_WINDOW_MS = 120_000

const awaitingCancelledRunStats = (run?: RunDetailResponse): boolean =>
  run?.status === "cancelled" && run.error_msg === "cancelled_by_user" &&
  !Array.isArray(run.stats?.source_statuses)

const shouldPollRunDetails = (run?: RunDetailResponse): boolean =>
  isWatchlistRunActive(run?.status) ||
  // The API marks cancellation immediately. The worker adds source_statuses when it saves its results.
  (awaitingCancelledRunStats(run) &&
    Math.abs(Date.now() - Date.parse(run?.finished_at ?? "")) < CANCELLATION_REFRESH_WINDOW_MS)

/** Maps failure kind → [i18n key, fallback] pairs for the "Common causes" section */
const COMMON_CAUSES_BY_KIND: Record<string, [string, string][]> = {
  auth: [
    ["watchlists:runs.detail.commonCauses.auth1", "Source requires authentication or API key"],
    ["watchlists:runs.detail.commonCauses.auth2", "Credentials expired or permissions changed"]
  ],
  rate_limit: [
    ["watchlists:runs.detail.commonCauses.rateLimit1", "Monitor schedule is too frequent for this source"],
    ["watchlists:runs.detail.commonCauses.rateLimit2", "Source has per-IP rate limits"]
  ],
  timeout: [
    ["watchlists:runs.detail.commonCauses.timeout1", "Source is slow to respond or temporarily unavailable"],
    ["watchlists:runs.detail.commonCauses.timeout2", "Too many concurrent requests — reduce concurrency"]
  ],
  dns: [
    ["watchlists:runs.detail.commonCauses.network1", "Source host is unreachable or has changed"],
    ["watchlists:runs.detail.commonCauses.network2", "Local network or DNS configuration issue"]
  ],
  network: [
    ["watchlists:runs.detail.commonCauses.network1", "Source host is unreachable or has changed"],
    ["watchlists:runs.detail.commonCauses.network2", "Local network or DNS configuration issue"]
  ],
  tls: [
    ["watchlists:runs.detail.commonCauses.tls1", "SSL certificate expired or self-signed"],
    ["watchlists:runs.detail.commonCauses.tls2", "Certificate chain is incomplete"]
  ]
}

const getRecoveryStateForSeverity = (
  severity: ReturnType<typeof mapWatchlistsError>["severity"] | string | null | undefined
): RecoveryState => {
  if (severity === "error") return "error"
  return "degraded"
}

const formatRunStatCount = (value: RunDetailResponse["stats"] extends infer Stats
  ? Stats extends Record<string, infer StatValue>
    ? StatValue
    : unknown
  : unknown): React.ReactNode => {
  if (typeof value === "number" || typeof value === "string") return value
  if (typeof value === "boolean") return value ? "Yes" : "No"
  return 0
}

export const RunDetailDrawer: React.FC<RunDetailDrawerProps> = ({
  runId,
  getMonitorName,
  open,
  onClose
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const { isConstrained } = useWatchlistsViewport()
  const hostedMode = isHostedTldwDeployment()
  const outputMetadataLabels = useMemo(() => createOutputMetadataLabels(t), [t])
  const [itemsPagination, setItemsPagination] = useState({ runId, page: 1, size: 20 })
  const itemsPage = itemsPagination.runId === runId ? itemsPagination.page : 1
  const itemsPageSize = itemsPagination.size
  const [updatingItemIds, setUpdatingItemIds] = useState<number[]>([])
  const [exportingTalliesCsv, setExportingTalliesCsv] = useState(false)
  const [streamState, setStreamState] = useState<StreamConnectionState>("disconnected")
  const [streamError, setStreamError] = useState<string | null>(null)
  const [lastStreamEventAt, setLastStreamEventAt] = useState<string | null>(null)
  const [streamingEnabled, setStreamingEnabled] = useState(true)
  const [cancelState, setCancelState] = useState<"idle" | "cancelling" | "failed-to-cancel">("idle")
  const [retryingRun, setRetryingRun] = useState(false)
  const [retryingDelivery, setRetryingDelivery] = useState(false)
  const [retryingAudio, setRetryingAudio] = useState(false)
  const [retryingStage, setRetryingStage] = useState<WatchlistBriefingRetryStage | null>(null)
  const [pendingDeliveryConfirmation, setPendingDeliveryConfirmation] = useState<{
    stage: WatchlistBriefingRetryStage
    reason: "unknown" | "repeat"
  } | null>(null)
  const [downloadingArtifactUrl, setDownloadingArtifactUrl] = useState<string | null>(null)
  const [resumingSourceIds, setResumingSourceIds] = useState<number[]>([])
  const [resumedSourceKeys, setResumedSourceKeys] = useState<string[]>([])
  const [logSearchQuery, setLogSearchQuery] = useState("")
  const [exportingDiagnostics, setExportingDiagnostics] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)
  const translationRef = useRef(t)
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const reconnectAttemptRef = useRef(0)
  const manuallyClosedRef = useRef(false)
  const currentStatusRef = useRef<string | null>(null)
  const runViewRef = useRef<symbol | null>(null)
  const lastHostedRunRef = useRef<{
    id: number
    status: string
    generation: number
    awaitingCancellationStats: boolean
  } | null>(null)
  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const wasOpenRef = useRef(false)
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setOutputsJobFilter = useWatchlistsStore((s) => s.setOutputsJobFilter)
  const setOutputsRunFilter = useWatchlistsStore((s) => s.setOutputsRunFilter)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const openSourceForm = useWatchlistsStore((s) => s.openSourceForm)

  const invalidateWatchlists = useInvalidateWatchlists()
  const cancelWatchlistsQuery = useCancelWatchlistsQuery()
  const refreshWatchlistsQuery = useRefreshWatchlistsQuery()
  const isCurrentWatchlistsAccount = useIsCurrentWatchlistsAccount()
  const accountGeneration = useWatchlistsAccountGeneration()
  const setQueryData = useSetWatchlistsQueryData()
  const { data: requestedDeliveries } = useWatchlistsQuery<WatchlistBriefingRetryStage[]>(
    "delivery-requests", runId, async () => [], { enabled: false }
  )
  const patchRunLists = usePatchRunLists()
  const runOpen = open && runId != null
  const hostedLiveUpdates =
    hostedMode && runOpen && streamingEnabled && cancelState !== "cancelling"
  const detailsQuery = useWatchlistsQuery("run-detail", runId, ({ signal }) => getRunDetails(runId!, signal), {
    enabled: runOpen,
    refetchInterval: (query) =>
      (hostedLiveUpdates || (runOpen && !hostedMode && streamingEnabled && streamState === "error")) &&
      shouldPollRunDetails(query.state.data)
        ? RUN_DETAILS_POLL_INTERVAL_MS
        : false
  })
  const data = runOpen ? detailsQuery.data : undefined
  const loading = runOpen && detailsQuery.isLoading
  const refreshingDetails = detailsQuery.isFetching
  const detailsError = detailsQuery.error ? mapWatchlistsError(detailsQuery.error, {
    t,
    context: t("watchlists:runs.detail.context", "run details"),
    fallbackMessage: t("watchlists:runs.detail.loadError", "Failed to load details"),
    operationLabel: t("watchlists:errors.operation.load", "load")
  }) : null
  const error = hostedMode && data ? null : detailsError

  const sourceParams = { page: 1, size: SOURCE_LOOKUP_LIMIT }
  const { data: sources } = useWatchlistsQuery("sources", sourceParams, ({ signal }) => fetchWatchlistSources(sourceParams, signal), {
    enabled: open
  })
  const sourceNamesById = useMemo(
    () => Object.fromEntries((sources?.items ?? []).map((source) => [source.id, source.name])),
    [sources]
  )
  const outputParams = { run_id: runId ?? undefined, page: 1, size: 1 }
  const linkedOutputsQuery = useWatchlistsQuery("outputs", outputParams, ({ signal }) => fetchWatchlistOutputs(outputParams, signal), {
    enabled: runOpen
  })
  const linkedOutputsLoading = linkedOutputsQuery.isFetching
  const linkedOutputs = linkedOutputsQuery.data
  const linkedOutputCount = linkedOutputs
    ? Math.max(0, linkedOutputs.total ?? linkedOutputs.items?.length ?? 0)
    : null

  const itemsParams = { run_id: runId ?? undefined, page: itemsPage, size: itemsPageSize }
  const itemsQuery = useWatchlistsQuery("items", itemsParams, ({ signal }) => fetchScrapedItems(itemsParams, signal), {
    enabled: runOpen
  })
  const items = itemsQuery.data?.items ?? []
  const itemsTotal = itemsQuery.data?.total ?? 0
  const itemsLoading = itemsQuery.isFetching

  const setData = useCallback((update: (previous: RunDetailResponse | undefined) => RunDetailResponse | undefined) => {
    setQueryData<RunDetailResponse>("run-detail", runId, update)
  }, [runId, setQueryData])

  const refreshHostedRunSnapshot = async (id: number) => {
    await refreshWatchlistsQuery("run-detail", id)
    await refreshWatchlistsQuery("items", { run_id: id }, { exact: false })
  }

  const audioTaskId = useMemo(() => {
    const stats = data?.stats as Record<string, unknown> | null | undefined
    const value = stats?.audio_briefing_task_id ?? stats?.audio_task_id
    if (typeof value === "string" && value.trim()) return value.trim()
    if (typeof value === "number" && Number.isFinite(value)) return String(value)
    return null
  }, [data?.stats])

  const audioParams = { runId, taskId: audioTaskId }
  const audioQuery = useWatchlistsQuery("run-audio", audioParams, ({ signal }) => getWatchlistRunAudio(runId!, signal), {
    enabled: runOpen && Boolean(audioTaskId)
  })
  const briefingQuery = useWatchlistsQuery<WatchlistBriefingProjection | null>(
    "run-briefing",
    { runId },
    async ({ signal }) => {
      if (runId == null || typeof getWatchlistRunBriefing !== "function") return null
      try {
        return await getWatchlistRunBriefing(runId, signal)
      } catch {
        return null
      }
    },
    { enabled: runOpen }
  )
  const briefing = briefingQuery.data ?? null
  const audioStatus = audioQuery.data ?? briefing?.audio ?? undefined
  const audioStatusLoading = audioQuery.isLoading
  const audioStatusError = audioQuery.error
    ? mapWatchlistsError(audioQuery.error, {
        t,
        context: t("watchlists:runs.detail.audioStatusContext", "audio status"),
        fallbackMessage: t("watchlists:runs.detail.audioStatusError", "Failed to load audio status"),
        operationLabel: t("watchlists:errors.operation.load", "load")
      }).description
    : null

  const audioSummary = useMemo(() => {
    const liveSummary = getAudioStatusSummary(audioStatus, outputMetadataLabels)
    if (liveSummary.requested) return liveSummary
    return getAudioStatusSummary(data?.stats, outputMetadataLabels)
  }, [audioStatus, data?.stats, outputMetadataLabels])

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

  const downloadJson = (content: unknown, filename: string): void => {
    const blob = new Blob([JSON.stringify(content, null, 2)], {
      type: "application/json;charset=utf-8"
    })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement("a")
    anchor.href = url
    anchor.download = filename
    document.body.appendChild(anchor)
    anchor.click()
    document.body.removeChild(anchor)
    URL.revokeObjectURL(url)
  }

  const clearReconnectTimer = () => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }
  }

  const closeStream = () => {
    clearReconnectTimer()
    if (wsRef.current && wsRef.current.readyState < WebSocket.CLOSING) {
      wsRef.current.close()
    }
    wsRef.current = null
    reconnectAttemptRef.current = 0
  }

  const appendLogText = (incoming: string) => {
    const MAX_LOG_CHARS = 200_000
    setData((prev) => {
      if (!prev) return prev
      const current = prev.log_text || ""
      const merged = `${current}${incoming}`
      if (merged.length <= MAX_LOG_CHARS) {
        return { ...prev, log_text: merged }
      }
      return {
        ...prev,
        log_text: merged.slice(-MAX_LOG_CHARS),
        truncated: true
      }
    })
  }

  const applyRunSnapshot = useCallback((
    run: {
      id: number
      job_id: number
      status: string
      started_at?: string | null
      finished_at?: string | null
    },
    stats: Record<string, RunStatsValue>,
    errorMsg?: string | null
  ) => {
    let mergedStatsForList: Record<string, RunStatsValue> = { ...stats }
    setData((prev) => {
      if (!prev) {
        return {
          id: run.id,
          job_id: run.job_id,
          status: run.status,
          started_at: run.started_at ?? null,
          finished_at: run.finished_at ?? null,
          stats,
          filter_tallies: null,
          error_msg: errorMsg ?? null,
          log_text: null,
          log_path: null,
          truncated: false,
          filtered_sample: null
        }
      }
      const mergedStats: Record<string, RunStatsValue> = { ...(prev.stats || {}) }
      Object.entries(stats).forEach(([key, value]) => {
        if (value !== undefined) {
          mergedStats[key] = value
        }
      })
      mergedStatsForList = mergedStats
      return {
        ...prev,
        id: run.id,
        job_id: run.job_id,
        status: run.status,
        started_at: run.started_at ?? prev.started_at,
        finished_at: run.finished_at ?? prev.finished_at,
        stats: mergedStats,
        error_msg: errorMsg ?? prev.error_msg
      }
    })

    patchRunLists(run.id, {
      status: run.status as RunStatus,
      started_at: run.started_at ?? null,
      finished_at: run.finished_at ?? null,
      stats: mergedStatsForList,
      error_msg: errorMsg ?? null
    })
  }, [patchRunLists, setData])

  useEffect(() => {
    currentStatusRef.current = data?.status || null
  }, [data?.status])

  useEffect(() => {
    translationRef.current = t
  }, [t])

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
    runViewRef.current = open && runId != null ? Symbol() : null
    setCancelState("idle")
    setStreamError(null)
    setLastStreamEventAt(null)
    setPendingDeliveryConfirmation(null)
    setLogSearchQuery("")
    if (!open) {
      setItemsPagination({ runId, page: 1, size: 20 })
      setStreamState("disconnected")
    }
    return () => {
      runViewRef.current = null
    }
  }, [open, runId])

  const pollingRunDetails = hostedLiveUpdates && shouldPollRunDetails(data)
  useEffect(() => {
    if (!pollingRunDetails || runId == null) return
    return () => {
      void cancelWatchlistsQuery("run-detail", runId)
    }
  }, [pollingRunDetails, runId, cancelWatchlistsQuery])

  useEffect(() => {
    if (!hostedLiveUpdates || !data || data.id !== runId) {
      lastHostedRunRef.current = null
      return
    }
    const previousRun = lastHostedRunRef.current
    const sameRun = previousRun?.id === runId && previousRun.generation === accountGeneration
    const awaitingCancellationStats = awaitingCancelledRunStats(data)
    lastHostedRunRef.current = {
      id: runId, status: data.status, generation: accountGeneration, awaitingCancellationStats
    }
    const statusChanged = sameRun && previousRun.status !== data.status
    patchRunLists(data.id, {
      status: data.status as RunStatus,
      started_at: data.started_at,
      finished_at: data.finished_at,
      stats: data.stats,
      error_msg: data.error_msg,
      log_path: data.log_path
    }, { statusChanged })
    if (sameRun && !awaitingCancellationStats && isWatchlistRunTerminal(data.status) &&
      (isWatchlistRunActive(previousRun.status) || previousRun.awaitingCancellationStats)) {
      void refreshWatchlistsQuery("items", { run_id: runId, page: itemsPage, size: itemsPageSize })
    }
  }, [accountGeneration, data, hostedLiveUpdates, itemsPage, itemsPageSize, patchRunLists, refreshWatchlistsQuery, runId])

  const itemsError = itemsQuery.error
  useEffect(() => {
    if (itemsError && runOpen) {
      console.error("Failed to fetch run items:", itemsError)
      message.error(translationRef.current("watchlists:runs.detail.itemsError", "Failed to load items"))
    }
  }, [itemsError, runOpen])

  const loadedRunStatus = data?.status ?? null
  const canStreamRun = loadedRunStatus != null && !isWatchlistRunTerminal(loadedRunStatus)

  useEffect(() => {
    if (!open || !runId || !streamingEnabled || hostedMode || !canStreamRun) {
      manuallyClosedRef.current = true
      closeStream()
      return
    }

    let disposed = false

    const connectStream = async () => {
      const attempt = reconnectAttemptRef.current
      setStreamState(attempt > 0 ? "reconnecting" : "connecting")
      setStreamError(null)

      try {
        const config = await tldwClient.getConfig()
        if (disposed) return
        if (!config) {
          setStreamState("error")
          setStreamError(t("watchlists:runs.detail.streamSetupError", "Failed to connect live stream"))
          return
        }
        const { url: wsUrl, protocols } = buildWatchlistsRunWebSocketConnection(config, runId)
        const ws = protocols.length > 0 ? new WebSocket(wsUrl, protocols) : new WebSocket(wsUrl)
        wsRef.current = ws

        ws.onopen = () => {
          if (disposed || wsRef.current !== ws) return
          reconnectAttemptRef.current = 0
          setStreamState("connected")
          setStreamError(null)
        }

        ws.onmessage = (event) => {
          if (disposed || wsRef.current !== ws || typeof event.data !== "string") return
          let parsedJson: unknown = null
          try {
            parsedJson = JSON.parse(event.data)
          } catch {
            return
          }

          const streamEvent = parseWatchlistsRunStreamPayload(parsedJson)
          if (!streamEvent) return
          setLastStreamEventAt(new Date().toISOString())

          if (streamEvent.type === "snapshot") {
            applyRunSnapshot(streamEvent.run, streamEvent.stats, streamEvent.error_msg)
            setData((prev) => {
              if (!prev) {
                return {
                  id: streamEvent.run.id,
                  job_id: streamEvent.run.job_id,
                  status: streamEvent.run.status,
                  started_at: streamEvent.run.started_at ?? null,
                  finished_at: streamEvent.run.finished_at ?? null,
                  stats: streamEvent.stats,
                  filter_tallies: null,
                  error_msg: streamEvent.error_msg ?? null,
                  log_text: typeof streamEvent.log_tail === "string" ? streamEvent.log_tail : null,
                  log_path: null,
                  truncated: Boolean(streamEvent.log_truncated),
                  filtered_sample: null
                }
              }
              return {
                ...prev,
                log_text: typeof streamEvent.log_tail === "string" ? streamEvent.log_tail : prev.log_text,
                truncated: Boolean(streamEvent.log_truncated || prev.truncated)
              }
            })
            return
          }

          if (streamEvent.type === "run_update") {
            applyRunSnapshot(streamEvent.run, streamEvent.stats, streamEvent.error_msg)
            return
          }

          if (streamEvent.type === "log") {
            appendLogText(streamEvent.text)
            return
          }

          if (streamEvent.type === "complete") {
            const finalStatus = streamEvent.status || currentStatusRef.current || "completed"
            setData((prev) => (prev ? { ...prev, status: finalStatus } : prev))
            patchRunLists(runId, { status: finalStatus as RunStatus })
            setStreamState("disconnected")
            manuallyClosedRef.current = true
            closeStream()
            void refreshWatchlistsQuery("run-detail", runId)
            void refreshWatchlistsQuery("items", { run_id: runId }, { exact: false })
          }
        }

        ws.onerror = () => {
          if (disposed || wsRef.current !== ws) return
          setStreamState("error")
          setStreamError(t("watchlists:runs.detail.streamError", "Live stream error"))
        }

        ws.onclose = () => {
          if (disposed || wsRef.current !== ws) return
          wsRef.current = null

          if (manuallyClosedRef.current) {
            setStreamState("disconnected")
            return
          }

          if (isWatchlistRunTerminal(currentStatusRef.current)) {
            setStreamState("disconnected")
            return
          }

          const nextAttempt = reconnectAttemptRef.current + 1
          reconnectAttemptRef.current = nextAttempt
          setStreamState("reconnecting")
          const delayMs = Math.min(1000 * 2 ** Math.max(nextAttempt - 1, 0), 10000)
          clearReconnectTimer()
          reconnectTimerRef.current = setTimeout(() => {
            if (!disposed) void connectStream()
          }, delayMs)
        }
      } catch (err) {
        if (disposed) return
        setStreamState("error")
        setStreamError(
          err instanceof Error
            ? err.message
            : t("watchlists:runs.detail.streamSetupError", "Failed to connect live stream")
        )
      }
    }

    manuallyClosedRef.current = false
    void connectStream()

    return () => {
      disposed = true
      manuallyClosedRef.current = true
      closeStream()
      setStreamState("disconnected")
    }
  }, [open, runId, streamingEnabled, hostedMode, canStreamRun, t, patchRunLists, setData, applyRunSnapshot, refreshWatchlistsQuery])

  // Calculate duration
  const calculateDuration = (): string => {
    if (!data?.started_at) return "-"
    const start = new Date(data.started_at)
    const end = data.finished_at ? new Date(data.finished_at) : new Date()
    const durationMs = end.getTime() - start.getTime()

    if (durationMs < 1000) {
      return t(
        "watchlists:runs.detail.duration.lessThanSecond",
        "<1 second"
      )
    }

    if (durationMs < 60000) {
      return t("watchlists:runs.detail.duration.seconds", "{{count}} seconds", {
        count: Math.max(1, Math.round(durationMs / 1000))
      })
    }

    if (durationMs < 3600000) {
      return t("watchlists:runs.detail.duration.minutes", "{{count}} minutes", {
        count: Math.max(1, Math.round(durationMs / 60000))
      })
    }

    return t("watchlists:runs.detail.duration.hours", "{{count}} hours", {
      count: Number((durationMs / 3600000).toFixed(1))
    })
  }

  const handleToggleReviewed = async (item: ScrapedItem, reviewed: boolean) => {
    if (updatingItemIds.includes(item.id)) return
    setUpdatingItemIds((prev) => [...prev, item.id])
    try {
      const updated = await updateScrapedItem(item.id, { reviewed })
      setQueryData<PaginatedResponse<ScrapedItem>>("items", itemsParams, (page) => page && {
        ...page,
        items: page.items.map((entry) => entry.id === item.id ? { ...entry, reviewed: updated.reviewed } : entry)
      })
      void invalidateWatchlists("items", "overview")
    } catch (err) {
      console.error("Failed to update item:", err)
      message.error(t("watchlists:runs.detail.itemsUpdateError", "Failed to update item"))
    } finally {
      setUpdatingItemIds((prev) => prev.filter((id) => id !== item.id))
    }
  }

  const handleExportTalliesCsv = async () => {
    if (!runId) return
    try {
      setExportingTalliesCsv(true)
      const csv = await exportRunTalliesCsv(runId)
      if (!csv || !csv.trim()) {
        message.warning(t("watchlists:runs.detail.talliesEmpty", "No tallies available to export"))
        return
      }
      downloadCsv(csv, `watchlists_run_${runId}_tallies_${Date.now()}.csv`)
      message.success(t("watchlists:runs.detail.talliesExported", "Tallies CSV exported"))
    } catch (err) {
      console.error("Failed to export run tallies CSV:", err)
      message.error(t("watchlists:runs.detail.talliesExportError", "Failed to export tallies CSV"))
    } finally {
      setExportingTalliesCsv(false)
    }
  }

  const handleCancelRun = async () => {
    const runView = runViewRef.current
    if (!runView || !runId || data?.id !== runId || cancelState === "cancelling") return
    const isCurrentRun = () => runViewRef.current === runView && isCurrentWatchlistsAccount()
    setCancelState("cancelling")
    try {
      const result = await cancelWatchlistRun(runId)
      if (!result?.cancelled) {
        if (!isCurrentRun()) return
        setCancelState("failed-to-cancel")
        message.error(t("watchlists:runs.cancelRunError", "Failed to cancel run"))
        return
      }
      const finishedAt = new Date().toISOString()
      if (hostedMode) await cancelWatchlistsQuery("run-detail", runId)
      if (!hostedMode || isCurrentRun()) {
        setData((prev) =>
          prev
            ? {
                ...prev,
                status: "cancelled",
                finished_at: prev.finished_at || finishedAt,
                error_msg: prev.error_msg || "cancelled_by_user"
              }
            : prev
        )
      }
      patchRunLists(runId, {
        status: "cancelled",
        finished_at: finishedAt,
        error_msg: "cancelled_by_user"
      })
      void invalidateWatchlists("runs", "jobs", "overview")
      if (hostedMode) void refreshHostedRunSnapshot(runId)
      if (!isCurrentRun()) return
      setCancelState("idle")
      message.success(t("watchlists:runs.cancelRunSuccess", "Run cancelled"))
      manuallyClosedRef.current = true
      closeStream()
      setStreamState("disconnected")
    } catch (err) {
      console.error("Failed to cancel run:", err)
      if (!isCurrentRun()) return
      setCancelState("failed-to-cancel")
      message.error(t("watchlists:runs.cancelRunError", "Failed to cancel run"))
    }
  }

  const renderItemStatus = (item: ScrapedItem) => {
    const normalized = String(item.status || "").toLowerCase()
    if (normalized === "ingested") {
      return <Badge variant="success" size="sm">{t("watchlists:runs.detail.itemsStatusCollected", "Collected")}</Badge>
    }
    if (normalized === "filtered") {
      return <Badge variant="secondary" size="sm">{t("watchlists:runs.detail.itemsStatusFiltered", "Excluded by filters")}</Badge>
    }
    if (normalized === "error") {
      return <Badge variant="warning" size="sm">{t("watchlists:runs.detail.itemsStatusSummaryOnly", "Summary only")}</Badge>
    }
    return <Badge variant="secondary" size="sm">{item.status}</Badge>
  }

  const itemColumns: ColumnsType<ScrapedItem> = [
    {
      title: t("watchlists:runs.detail.itemsColumns.title", "Title"),
      dataIndex: "title",
      key: "title",
      width: 220,
      render: (title: string | null, record) => {
        const safeUrl = safeExternalUrl(record.url)
        return (
        <div className="space-y-1">
          <div className="font-medium">
            {safeUrl ? (
              <a
                href={safeUrl}
                target="_blank"
                rel="noreferrer"
                className="text-primary hover:underline"
              >
                {title || safeUrl}
              </a>
            ) : (
              title || t("watchlists:runs.detail.itemsUntitled", "Untitled")
            )}
          </div>
          {record.summary && (
            <div className="text-xs text-text-muted line-clamp-2">{stripHtmlToText(record.summary)}</div>
          )}
        </div>
        )
      }
    },
    {
      title: t("watchlists:runs.detail.itemsColumns.status", "Status"),
      dataIndex: "status",
      key: "status",
      width: 100,
      render: (_status: string, record) => renderItemStatus(record)
    },
    {
      title: t("watchlists:runs.detail.itemsColumns.reviewed", "Reviewed"),
      dataIndex: "reviewed",
      key: "reviewed",
      width: 85,
      render: (_: boolean, record) => (
        <Switch
          aria-label={reviewLabel(record)}
          checked={record.reviewed}
          onChange={(checked) => handleToggleReviewed(record, checked)}
          loading={updatingItemIds.includes(record.id)}
          size="small"
        />
      )
    },
    {
      title: t("watchlists:runs.detail.itemsColumns.source", "Source"),
      dataIndex: "source_id",
      key: "source_id",
      width: 130,
      render: (sourceId: number) => {
        const sourceReference = t(
          "watchlists:runs.detail.itemsSourceReference",
          "#{{id}}",
          { id: sourceId }
        )
        const sourceName = sourceNamesById[sourceId]
        if (!sourceName) return sourceReference

        return (
          <Tooltip title={sourceReference}>
            <span className="text-sm text-text-muted">{sourceName}</span>
          </Tooltip>
        )
      }
    },
    {
      title: t("watchlists:runs.detail.itemsColumns.published", "Published"),
      dataIndex: "published_at",
      key: "published_at",
      width: 110,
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
      title: t("watchlists:runs.detail.itemsColumns.created", "Ingested"),
      dataIndex: "created_at",
      key: "created_at",
      width: 110,
      render: (date: string) => (
        <span className="text-sm text-text-muted">
          {formatRelativeTime(date, t)}
        </span>
      )
    }
  ]

  const getItemTitle = (item: ScrapedItem): string =>
    item.title || item.url || t("watchlists:runs.detail.itemsUntitled", "Untitled")

  const reviewLabel = (item: ScrapedItem) => {
    const title = getItemTitle(item)
    const ambiguous = !item.title || items.some(other => other.id !== item.id && other.title === item.title)
    return t("watchlists:runs.detail.toggleReviewedAria", "Toggle reviewed for {{title}}", {
      title: ambiguous ? `${title} (#${item.id})` : title
    })
  }

  const renderItemSource = (sourceId: number) => {
    const sourceReference = t(
      "watchlists:runs.detail.itemsSourceReference",
      "#{{id}}",
      { id: sourceId }
    )
    const sourceName = sourceNamesById[sourceId]
    if (!sourceName) return sourceReference
    return sourceName
  }

  const renderConstrainedItems = () => (
    <div className="space-y-3" data-testid="watchlists-run-items-constrained-list">
      {items.map((item) => {
        const title = getItemTitle(item)
        const itemSafeUrl = safeExternalUrl(item.url)
        return (
          <article
            key={item.id}
            className="rounded-lg border border-border bg-surface p-3"
            data-testid={`watchlists-run-item-card-${item.id}`}
          >
            <div className="space-y-1">
              <div className="font-medium text-text">{title}</div>
              {item.summary && (
                <div className="text-xs text-text-muted line-clamp-2">{stripHtmlToText(item.summary)}</div>
              )}
            </div>

            <div className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.detail.itemsColumns.status", "Status")}
                </div>
                {renderItemStatus(item)}
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.detail.itemsColumns.source", "Source")}
                </div>
                <span className="text-text-muted">{renderItemSource(item.source_id)}</span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.detail.itemsColumns.published", "Published")}
                </div>
                <span className="text-text-muted">
                  {item.published_at ? formatRelativeTime(item.published_at, t) : "-"}
                </span>
              </div>
              <div>
                <div className="text-xs font-medium text-text-subtle">
                  {t("watchlists:runs.detail.itemsColumns.created", "Ingested")}
                </div>
                <span className="text-text-muted">
                  {item.created_at ? formatRelativeTime(item.created_at, t) : "-"}
                </span>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-2">
                <Switch
                  checked={item.reviewed}
                  onChange={(checked) => handleToggleReviewed(item, checked)}
                  loading={updatingItemIds.includes(item.id)}
                  size="small"
                  aria-label={reviewLabel(item)}
                />
                <span className="text-xs text-text-muted">
                  {item.reviewed
                    ? t("watchlists:runs.detail.reviewed", "Reviewed")
                    : t("watchlists:runs.detail.needsReview", "Needs review")}
                </span>
              </span>
              {itemSafeUrl ? (
                <a href={itemSafeUrl} target="_blank" rel="noreferrer" className="text-sm text-primary hover:underline">
                  {t("watchlists:runs.detail.openSource", "Open source")}
                </a>
              ) : null}
            </div>
          </article>
        )
      })}
      <div className="text-xs text-text-subtle">
        {t("watchlists:runs.detail.itemsTotal", "{{total}} items", { total: itemsTotal, count: itemsTotal })}
      </div>
      {itemsTotal > itemsPageSize && (
        <Pagination
          current={itemsPage}
          pageSize={itemsPageSize}
          total={itemsTotal}
          showSizeChanger
          showTotal={(total) => t("watchlists:runs.detail.itemsTotal", "{{total}} items", { total, count: total })}
          onChange={(page, size) => setItemsPagination({ runId, page, size })}
        />
      )}
    </div>
  )

  const streamStateColorMap: Record<StreamConnectionState, string> = {
    connecting: "blue",
    connected: "green",
    reconnecting: "gold",
    disconnected: "default",
    error: "red"
  }

  const streamStateLabelMap: Record<StreamConnectionState, string> = {
    connecting: t("watchlists:runs.detail.streamState.connecting", "Connecting"),
    connected: t("watchlists:runs.detail.streamState.connected", "Connected"),
    reconnecting: t("watchlists:runs.detail.streamState.reconnecting", "Reconnecting"),
    disconnected: t("watchlists:runs.detail.streamState.disconnected", "Disconnected"),
    error: t("watchlists:runs.detail.streamState.error", "Error")
  }

  const failureKind = useMemo(
    () => classifyRunFailure(data?.error_msg),
    [data?.error_msg]
  )

  const remediationHint = useMemo(
    () => getRunFailureHint(data?.error_msg, t),
    [data?.error_msg, t]
  )

  const showSourceRecoveryAction = failureKind === "auth" ||
    failureKind === "timeout" ||
    failureKind === "dns" ||
    failureKind === "tls" ||
    failureKind === "network"

  const handleRetryRun = async () => {
    if (!data?.job_id || retryingRun) return
    setRetryingRun(true)
    try {
      const rerun = await triggerWatchlistRun(data.job_id)
      void invalidateWatchlists("runs", "jobs", "overview")
      message.success(
        t("watchlists:runs.detail.retryTriggered", "Retry started as run #{{id}}.", {
          id: rerun.id
        })
      )
      setActiveTab("runs")
      onClose()
    } catch (err) {
      console.error("Failed to trigger retry run:", err)
      message.error(t("watchlists:runs.detail.retryError", "Failed to retry run"))
    } finally {
      setRetryingRun(false)
    }
  }

  const resolveDeliveryRetryStage = (): WatchlistBriefingRetryStage => {
    const emailStage = briefing?.stages?.["deliver:email"]
    const chatbookStage = briefing?.stages?.["deliver:chatbook"]
    if (
      emailStage &&
      (emailStage.status === "failed" ||
        emailStage.outcome === "failed" ||
        emailStage.outcome === "unknown" ||
        emailStage.retryable)
    ) {
      return "deliver:email"
    }
    if (
      chatbookStage &&
      (chatbookStage.status === "failed" ||
        chatbookStage.outcome === "failed" ||
        chatbookStage.outcome === "unknown" ||
        chatbookStage.retryable)
    ) {
      return "deliver:chatbook"
    }
    if (briefing?.delivery?.chatbook && !briefing?.delivery?.email) {
      return "deliver:chatbook"
    }
    return "deliver:email"
  }

  const isUnknownDeliveryOutcome = (stage: WatchlistBriefingRetryStage): boolean => {
    const stageInfo = briefing?.stages?.[stage]
    return (
      stageInfo?.outcome === "unknown" ||
      stageInfo?.outcome === "sending" ||
      briefing?.delivery_status === "unknown"
    )
  }

  const handleRetryDelivery = async (
    options?: { stage?: WatchlistBriefingRetryStage; confirmUnknown?: boolean; confirmRepeat?: boolean }
  ) => {
    if (!runId || retryingDelivery) return
    const targetStage = options?.stage ?? resolveDeliveryRetryStage()
    const unknownOutcome = isUnknownDeliveryOutcome(targetStage)
    if (unknownOutcome && !options?.confirmUnknown) {
      setPendingDeliveryConfirmation({ stage: targetStage, reason: "unknown" })
      return
    }
    if (!unknownOutcome && requestedDeliveries?.includes(targetStage) && !options?.confirmRepeat) {
      setPendingDeliveryConfirmation({ stage: targetStage, reason: "repeat" })
      return
    }
    setRetryingDelivery(true)
    try {
      const projection = await retryWatchlistBriefingStage(runId, targetStage, {
        ...(options?.confirmUnknown ? { confirm_unknown_delivery_retry: true } : {})
      })
      setPendingDeliveryConfirmation(null)
      if (projection) {
        setQueryData<WatchlistBriefingProjection | null>("run-briefing", { runId }, () => projection)
      }
      const stageOutcome = projection?.stages?.[targetStage]?.status
      if (stageOutcome === "skipped") {
        message.warning(
          t("watchlists:runs.detail.deliveryRetrySkipped", "Delivery retry was not started.")
        )
        return
      }
      setQueryData<WatchlistBriefingRetryStage[]>("delivery-requests", runId, previous =>
        previous?.includes(targetStage) ? previous : [...(previous ?? []), targetStage]
      )
      message.success(
        t("watchlists:runs.detail.deliveryRetrySuccess", "Delivery retry completed for output #{{id}}.", {
          id:
            (projection?.output && typeof projection.output.id === "number"
              ? projection.output.id
              : null) ?? "-"
        })
      )
      void invalidateWatchlists("run-detail", "run-briefing", "outputs", "overview")
    } catch (err) {
      const detail = err instanceof Error ? err.message.toLowerCase() : String(err).toLowerCase()
      if (
        !options?.confirmUnknown &&
        (detail.includes("confirm_unknown_delivery_retry") || detail.includes("unknown"))
      ) {
        setPendingDeliveryConfirmation({ stage: targetStage, reason: "unknown" })
        return
      }
      console.error("Failed to retry delivery:", err)
      message.error(t("watchlists:runs.detail.deliveryRetryError", "Failed to retry delivery"))
    } finally {
      setRetryingDelivery(false)
    }
  }

  const handleRetryAudio = async () => {
    if (!runId || retryingAudio) return
    setRetryingAudio(true)
    setRetryingStage("generate_audio")
    try {
      const projection = await retryWatchlistBriefingStage(runId, "generate_audio")
      if (projection) {
        setQueryData<WatchlistBriefingProjection | null>("run-briefing", { runId }, () => projection)
      }
      const audioStage = projection?.stages?.generate_audio
      if (audioStage?.status === "skipped") {
        message.warning(
          t("watchlists:runs.detail.audioRetrySkipped", "Audio retry was not started.")
        )
        return
      }
      const nextAudio = projection?.audio
      const nextTaskId = nextAudio?.task_id ?? audioStage?.task_id ?? audioStage?.scheduler_task_id
      if (nextAudio) {
        setQueryData<WatchlistRunAudioStatus>("run-audio", audioParams, () => nextAudio)
        if (nextTaskId) {
          setQueryData<WatchlistRunAudioStatus>("run-audio", { runId, taskId: nextTaskId }, () => nextAudio)
        }
      } else if (nextTaskId) {
        const pending: WatchlistRunAudioStatus = {
          run_id: runId,
          task_id: nextTaskId,
          status: "pending",
          audio_uri: null,
          download_url: null,
          error: null
        }
        setQueryData<WatchlistRunAudioStatus>("run-audio", audioParams, () => pending)
        setQueryData<WatchlistRunAudioStatus>("run-audio", { runId, taskId: nextTaskId }, () => pending)
      } else {
        void invalidateWatchlists("run-audio")
      }
      message.success(
        t("watchlists:runs.detail.audioRetrySuccess", "Audio retry queued.")
      )
      void invalidateWatchlists("run-detail", "run-briefing", "outputs", "overview")
    } catch (err) {
      console.error("Failed to retry audio:", err)
      message.error(t("watchlists:runs.detail.audioRetryError", "Failed to retry audio"))
    } finally {
      setRetryingAudio(false)
      setRetryingStage(null)
    }
  }

  const handleRetryBriefingStage = async (stageName: WatchlistBriefingRetryStage) => {
    if (!runId || retryingStage != null) return
    if (stageName.startsWith("deliver:")) {
      await handleRetryDelivery({ stage: stageName })
      return
    }
    if (stageName === "generate_audio") {
      await handleRetryAudio()
      return
    }
    setRetryingStage(stageName)
    try {
      const projection = await retryWatchlistBriefingStage(runId, stageName)
      if (projection) {
        setQueryData<WatchlistBriefingProjection | null>("run-briefing", { runId }, () => projection)
      }
      const stageOutcome = projection?.stages?.[stageName]?.status
      if (stageOutcome === "skipped") {
        message.warning(
          t("watchlists:runs.detail.stageRetrySkipped", "Stage retry was not started.")
        )
        return
      }
      message.success(
        t("watchlists:runs.detail.stageRetryStarted", "Retry started for {{stage}}.", {
          stage: stageName.replaceAll("_", " ")
        })
      )
      void invalidateWatchlists("run-detail", "run-briefing", "run-audio", "outputs", "overview")
    } catch (err) {
      console.error("Failed to retry briefing stage:", err)
      message.error(t("watchlists:runs.detail.stageRetryError", "Failed to retry briefing stage"))
    } finally {
      setRetryingStage(null)
    }
  }

  const handleDownloadAudioArtifact = async (
    downloadUrl: string,
    filename: string,
    mimeType?: string | null
  ) => {
    if (downloadingArtifactUrl) return
    setDownloadingArtifactUrl(downloadUrl)
    try {
      const blob = await fetchWatchlistArtifactBlob(downloadUrl, {
        mimeType: mimeType || undefined
      })
      const objectUrl = createWatchlistArtifactObjectUrl(blob)
      try {
        const anchor = document.createElement("a")
        anchor.href = objectUrl
        anchor.download = filename
        document.body.appendChild(anchor)
        anchor.click()
        document.body.removeChild(anchor)
      } finally {
        revokeWatchlistArtifactObjectUrl(objectUrl)
      }
    } catch (err) {
      console.error("Failed to download audio artifact:", err)
      message.error(
        err instanceof Error && err.message
          ? err.message
          : "Failed to download audio artifact"
      )
    } finally {
      setDownloadingArtifactUrl(null)
    }
  }

  const handleResumeSource = async (sourceId: number) => {
    if (resumingSourceIds.includes(sourceId) || typeof updateWatchlistSource !== "function") return
    setResumingSourceIds((prev) => [...prev, sourceId])
    try {
      await updateWatchlistSource(sourceId, { active: true })
      if (runId != null) {
        const key = `${runId}:${sourceId}`
        setResumedSourceKeys((prev) => (prev.includes(key) ? prev : [...prev, key]))
      }
      message.success(t("watchlists:sources.enabled", "Source enabled"))
      void invalidateWatchlists("sources", "source-seen", "run-detail", "overview")
    } catch (err) {
      console.error("Failed to resume source:", err)
      message.error(t("watchlists:sources.toggleError", "Failed to update source"))
    } finally {
      setResumingSourceIds((prev) => prev.filter((id) => id !== sourceId))
    }
  }

  const handleCopyLogs = async () => {
    if (!data?.log_text) return
    try {
      await navigator.clipboard.writeText(data.log_text)
      message.success("Logs copied to clipboard")
    } catch {
      message.error("Could not copy logs to clipboard")
    }
  }

  const handleDownloadDiagnostics = async () => {
    if (!runId || exportingDiagnostics) return
    setExportingDiagnostics(true)
    try {
      const diagnostics = await getWatchlistRunDiagnostics(runId)
      downloadJson(diagnostics, `watchlists_run_${runId}_diagnostics_${Date.now()}.json`)
      message.success(t("watchlists:runs.detail.diagnosticsExported", "Diagnostics downloaded"))
    } catch (err) {
      console.error("Failed to download run diagnostics:", err)
      message.error(t("watchlists:runs.detail.diagnosticsExportError", "Failed to download diagnostics"))
    } finally {
      setExportingDiagnostics(false)
    }
  }

  const handleEditMonitor = () => {
    if (!data?.job_id) return
    setActiveTab("jobs")
    openJobForm(data.job_id)
    onClose()
  }

  const handleOpenSources = () => {
    setActiveTab("sources")
    onClose()
  }

  const handleEditSource = (sourceId: number) => {
    setActiveTab("sources")
    openSourceForm(sourceId)
    onClose()
  }

  const handleOpenOutputs = () => {
    if (!data) return
    setOutputsJobFilter(data.job_id)
    setOutputsRunFilter(data.id)
    setActiveTab("outputs")
    onClose()
  }

  const renderAudioStatusPanel = () => {
    const displayAudioTaskId = audioStatus?.task_id || audioTaskId
    if (!displayAudioTaskId && !audioSummary.requested) return null

    const hasFinalAudio = Boolean(audioSummary.downloadUrl || audioSummary.finalArtifact)
    const hasAudioArtifacts = Boolean(
      audioSummary.scriptArtifact ||
        audioSummary.speakerArtifacts.length > 0 ||
        audioSummary.finalArtifact
    )
    const statusText = audioStatusLoading
      ? t("watchlists:runs.detail.audioStatusLoading", LOADING_STATE_LABEL)
      : audioStatusError
        ? t("watchlists:runs.detail.audioStatusUnavailable", "Unknown")
        : audioSummary.statusLabel
    const renderArtifact = (artifact: AudioArtifactSummary, key: string) => {
      const artifactUrl = artifact.downloadUrl
      const filename = artifact.displayName || `${artifact.label.toLowerCase().replace(/\s+/g, "_")}`
      return (
        <div key={key}>
          <div className="font-medium text-text">{artifact.label}</div>
          {artifact.displayName ? <div>{artifact.displayName}</div> : null}
          {artifactUrl ? (
            <Button
              type="link"
              size="small"
              className="px-0 h-auto"
              loading={downloadingArtifactUrl === artifactUrl}
              aria-label={t("watchlists:runs.detail.openAudioArtifactAria", "Open {{label}}", {
                label: artifact.label
              })}
              onClick={() => void handleDownloadAudioArtifact(artifactUrl, filename, artifact.mimeType)}
            >
              {t("watchlists:runs.detail.openAudioArtifact", "Open")}
            </Button>
          ) : null}
        </div>
      )
    }

    return (
      <div
        className="rounded-lg border border-border bg-surface p-3 space-y-2"
        data-testid="watchlists-run-audio-status"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-sm font-medium text-text">
              {t("watchlists:runs.detail.audioStatusTitle", "Audio briefing")}
            </div>
            <div className="text-xs text-text-muted">
              {displayAudioTaskId
                ? t("watchlists:runs.detail.audioTask", "Task {{taskId}}", {
                    taskId: displayAudioTaskId
                  })
                : t("watchlists:runs.detail.audioNoTask", "No audio task created")}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant={audioStatusError ? "danger" : tagColorToBadgeVariant(audioSummary.statusColor)} size="sm">
              {statusText}
            </Badge>
            {audioSummary.stale && (
              <Badge variant="warning" size="sm">{t("watchlists:runs.detail.audioStale", "Stale")}</Badge>
            )}
          </div>
        </div>

        {audioSummary.supersededBy && (
          <div className="text-xs text-warn">
            {t("watchlists:runs.detail.audioSupersededBy", "Superseded by {{requestId}}", {
              requestId: audioSummary.supersededBy
            })}
          </div>
        )}

        {audioStatusError ? (
          <div className="text-xs text-danger">{audioStatusError}</div>
        ) : audioSummary.fallbackReason ? (
          audioSummary.status === "fallback" ? (
            <div className="text-xs text-warn">
              {t("watchlists:runs.detail.audioFallback", "Fallback: {{reason}}", {
                reason: audioSummary.fallbackReason
              })}
            </div>
          ) : (
            <div className="text-xs text-warn">
              {t("watchlists:runs.detail.audioReason", "Reason: {{reason}}", {
                reason: audioSummary.fallbackReason
              })}
            </div>
          )
        ) : null}

        {hasFinalAudio && (
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <span className="font-medium text-text">
              {t("watchlists:runs.detail.audioFinalAvailable", "Final audio available")}
            </span>
            {audioSummary.downloadUrl && (
              <Button
                type="link"
                size="small"
                className="px-0 h-auto"
                loading={downloadingArtifactUrl === audioSummary.downloadUrl}
                onClick={() =>
                  void handleDownloadAudioArtifact(
                    audioSummary.downloadUrl!,
                    `watchlists_run_${runId}_audio.mp3`,
                    audioStatus?.mime_type ?? "audio/mpeg"
                  )
                }
              >
                {t("watchlists:runs.detail.audioDownloadFinal", "Download final audio")}
              </Button>
            )}
          </div>
        )}

        {hasAudioArtifacts && (
          <div className="space-y-2" data-testid="watchlists-run-audio-artifacts">
            <div className="text-sm font-medium text-text">
              {t("watchlists:runs.detail.audioArtifactsLabel", "Audio artifacts")}
            </div>
            <div className="grid gap-2 text-xs text-text-muted sm:grid-cols-2">
              {audioSummary.scriptArtifact && (
                renderArtifact(audioSummary.scriptArtifact, "script")
              )}
              {audioSummary.speakerArtifacts.map((artifact, index) => (
                renderArtifact(artifact, `${artifact.speakerId || artifact.label}-${index}`)
              ))}
              {audioSummary.finalArtifact && (
                renderArtifact(audioSummary.finalArtifact, "final")
              )}
            </div>
          </div>
        )}

        {(displayAudioTaskId ||
          audioSummary.status === "queue_unavailable" ||
          audioSummary.status === "enqueue_failed" ||
          audioSummary.status === "failed") && (
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="small"
              onClick={handleRetryAudio}
              loading={retryingAudio}
            >
              {t("watchlists:runs.detail.retryAudio", "Retry audio")}
            </Button>
          </div>
        )}
      </div>
    )
  }

  const renderBriefingPipelinePanel = () => {
    const stages = briefing?.stages
    if (!stages || Object.keys(stages).length === 0) return null

    const orderedStageKeys: string[] = [
      "render_text",
      "persist_text",
      "compose_audio_script",
      "persist_audio_script",
      "generate_audio",
      "persist_audio",
      "deliver:email",
      "deliver:chatbook"
    ]
    const stageLabels: Record<string, string> = {
      render_text: t("watchlists:runs.detail.stages.renderText", "Generate report"),
      persist_text: t("watchlists:runs.detail.stages.persistText", "Save report"),
      compose_audio_script: t("watchlists:runs.detail.stages.composeAudioScript", "Compose audio script"),
      persist_audio_script: t("watchlists:runs.detail.stages.persistAudioScript", "Save audio script"),
      generate_audio: t("watchlists:runs.detail.stages.generateAudio", "Generate audio"),
      persist_audio: t("watchlists:runs.detail.stages.persistAudio", "Save audio"),
      "deliver:email": t("watchlists:runs.detail.stages.deliverEmail", "Email delivery"),
      "deliver:chatbook": t("watchlists:runs.detail.stages.deliverChatbook", "Chatbook delivery")
    }
    const extraKeys = Object.keys(stages).filter((key) => !orderedStageKeys.includes(key))
    const visibleStageKeys = [...orderedStageKeys, ...extraKeys].filter((key) => Boolean(stages[key]))
    if (visibleStageKeys.length === 0) return null

    return (
      <div
        className="rounded-lg border border-border bg-surface p-3 space-y-2.5"
        data-testid="watchlists-run-briefing-stages"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-sm font-medium text-text">
              {t("watchlists:runs.detail.briefingPipelineTitle", "Briefing pipeline stages")}
            </div>
            <div className="text-xs text-text-muted">
              {t(
                "watchlists:runs.detail.briefingPipelineSubtitle",
                "Inspect or retry individual report, audio, and delivery stages without re-running feed collection."
              )}
            </div>
          </div>
          {briefing?.artifact_status && (
            <StatusTag status={briefing.artifact_status} />
          )}
        </div>
        <div className="divide-y divide-border/70 rounded-md border border-border/70">
          {visibleStageKeys.map((stageKey) => {
            const stage = stages[stageKey]
            const status = String(stage.outcome || stage.status || "unknown")
            const isDelivery = stageKey.startsWith("deliver:")
            const isUnknownDelivery = isDelivery && status === "unknown"
            const canRetry =
              isUnknownDelivery ||
              (stage.retryable === true && ["failed", "cancelled"].includes(String(stage.status || "")))
            const stageError =
              typeof stage.code === "string" && stage.code.trim().length > 0
                ? stage.code.trim()
                : null
            const stageLabel = stageLabels[stageKey] || stageKey.replaceAll("_", " ")
            return (
              <div
                key={stageKey}
                className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs"
                data-testid={`run-detail-stage-${stageKey}`}
              >
                <div className="min-w-0 flex-1 space-y-0.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium text-text">{stageLabel}</span>
                    <StatusTag status={status} />
                  </div>
                  {stageError && (
                    <div className="text-text-muted break-words">{stageError}</div>
                  )}
                </div>
                {canRetry && (
                  <Button
                    size="small"
                    danger={!isUnknownDelivery}
                    loading={
                      retryingStage === stageKey ||
                      (isDelivery && retryingDelivery) ||
                      (stageKey === "generate_audio" && retryingAudio)
                    }
                    data-testid={`run-detail-retry-stage-${stageKey}`}
                    onClick={() => void handleRetryBriefingStage(stageKey as WatchlistBriefingRetryStage)}
                  >
                    {isUnknownDelivery
                      ? t("watchlists:overview.latest.delivery.reviewRetry", "Review and retry")
                      : t("watchlists:runs.detail.retryStageAction", "Retry {{stage}}", {
                          stage: stageLabel
                        })}
                  </Button>
                )}
              </div>
            )
          })}
        </div>
      </div>
    )
  }

  const hasRetryableDeliveryStage = Boolean(
    briefing?.stages?.["deliver:email"]?.retryable ||
    briefing?.stages?.["deliver:chatbook"]?.retryable ||
    briefing?.stages?.["deliver:email"]?.outcome === "unknown" ||
    briefing?.stages?.["deliver:chatbook"]?.outcome === "unknown"
  )

  const hasSourceResults = Array.isArray(data?.stats?.source_statuses) && data.stats.source_statuses.length > 0
  const monitorName = data ? getMonitorName?.(data.job_id) : undefined
  const runFinished = Boolean(data && isWatchlistRunTerminal(data.status))

  const tabItems = [
    {
      key: "stats",
      label: t("watchlists:runs.detail.stats", "Statistics"),
      children: (
        <div className="space-y-4">
          {renderBriefingPipelinePanel()}
          {renderAudioStatusPanel()}

          {data && (
            <Descriptions
              column={{ xs: 1, sm: 2, md: 2, lg: 2, xl: 2, xxl: 2 }}
              size="small"
              bordered
              styles={{
                label: { color: "rgb(var(--color-text-muted))", whiteSpace: "nowrap" },
                content: { color: "rgb(var(--color-text))" }
              }}
            >
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.status", "Status")}>
                <StatusTag status={data.status} />
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.duration", "Duration")}>
                {calculateDuration()}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.started", "Started")}>
                {data.started_at ? formatRelativeTime(data.started_at, t) : "-"}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.finished", "Finished")}>
                {data.finished_at ? formatRelativeTime(data.finished_at, t) : "-"}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.itemsFound", "Items Found")}>
                {formatRunStatCount(data.stats?.items_found)}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.itemsIngested", "Items Ingested")}>
                {formatRunStatCount(data.stats?.items_ingested)}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.itemsFiltered", "Items Filtered")}>
                {formatRunStatCount(data.stats?.items_filtered)}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.sourceErrors", "Feeds with problems")}>
                {formatRunStatCount(data.stats?.source_errors ?? data.stats?.items_errored)}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:runs.detail.statsLabels.monitor", "Monitor")}>
                <Button
                  size="small"
                  type="text"
                  className="px-0 !text-primaryStrong hover:!underline dark:!text-primary"
                  onClick={handleEditMonitor}
                >
                  {monitorName || t("watchlists:runs.detail.openMonitor", "Open monitor settings")}
                </Button>
              </Descriptions.Item>
            </Descriptions>
          )}

          <RunSourceResults
            statuses={data?.stats?.source_statuses}
            sourceNamesById={sourceNamesById}
            onEditSource={handleEditSource}
            onResumeSource={(sourceId) => void handleResumeSource(sourceId)}
            resumingSourceIds={resumingSourceIds}
            resumedSourceIds={
              runId != null
                ? resumedSourceKeys
                    .filter((key) => key.startsWith(`${runId}:`))
                    .map((key) => Number(key.split(":")[1]))
                    .filter((id) => Number.isFinite(id))
                : []
            }
          />

          {data?.status && String(data.status).toLowerCase() === "cancelled" && (
            <div className="mt-4">
              <Alert
                variant="info"
                title={t("watchlists:runs.detail.cancelledTitle", "Cancelled by user")}
              >
                {t(
                  "watchlists:runs.detail.cancelledDescription",
                  "This run was stopped before finishing. Items already collected remain available."
                )}
              </Alert>
            </div>
          )}

          {data?.error_msg && String(data.status || "").toLowerCase() !== "cancelled" && (
            <div className="mt-4 space-y-3">
              <RecoveryCallout
                state="degraded"
                title={t("watchlists:runs.detail.remediationTitle", "Suggested recovery steps")}
                message={hasSourceResults
                  ? t(
                      "watchlists:runs.detail.remediationSources",
                      "Edit or remove the feeds marked above, then retry. Updates already collected are kept."
                    )
                  : remediationHint || t(
                      "watchlists:runs.detail.remediationFallback",
                      "Open logs and adjust source or monitor settings, then retry."
                    )}
                primaryAction={{
                  label: t("watchlists:runs.detail.retryRun", "Retry run"),
                  onClick: handleRetryRun,
                  loading: retryingRun
                }}
                secondaryActions={[
                  {
                    label: t("watchlists:runs.detail.editMonitor", "Edit monitor schedule"),
                    onClick: handleEditMonitor
                  },
                  ...(showSourceRecoveryAction
                    ? [
                        {
                          label: t("watchlists:runs.detail.openSources", "Review source settings"),
                          onClick: handleOpenSources
                        }
                      ]
                    : [])
                ]}
              />
              {!hasSourceResults && (
                <div className="p-3 bg-danger/10 border border-danger/30 rounded text-sm text-danger font-mono">
                  {data.error_msg}
                </div>
              )}
              {/* Common causes by failure kind */}
              {failureKind && failureKind !== "unknown" && (
                <Alert
                  variant="info"
                  title={t("watchlists:runs.detail.commonCausesTitle", "Common causes")}
                >
                  <ul className="list-disc pl-4 text-sm space-y-1">
                    {(COMMON_CAUSES_BY_KIND[failureKind] ?? []).map(([key, fallback]) => (
                      <li key={key}>{t(key, fallback)}</li>
                    ))}
                  </ul>
                </Alert>
              )}
            </div>
          )}

          {data && (
            <Alert
              variant="info"
              title={t("watchlists:runs.detail.reportsTitle", "Reports and settings")}
            >
              <div className="space-y-2">
                <p>
                  {t("watchlists:runs.detail.reportsProduced", "Reports produced by this run: {{count}}", {
                    count: linkedOutputCount ?? 0
                  })}
                </p>
                <div className="flex flex-wrap gap-2">
                  <Button size="small" onClick={handleEditMonitor}>
                    {t("watchlists:runs.detail.openMonitor", "Open monitor")}
                  </Button>
                  <Button
                    size="small"
                    type="primary"
                    loading={linkedOutputsLoading}
                    onClick={handleOpenOutputs}
                  >
                    {t("watchlists:runs.detail.openRunOutputs", "Open reports for this run")}
                  </Button>
                  <Button
                    size="small"
                    loading={retryingDelivery}
                    disabled={(linkedOutputCount ?? 0) <= 0 && !hasRetryableDeliveryStage}
                    onClick={() => void handleRetryDelivery()}
                  >
                    {t("watchlists:runs.detail.retryDelivery", "Retry delivery")}
                  </Button>
                  <Button
                    size="small"
                    icon={<Download className="h-3.5 w-3.5" />}
                    loading={exportingDiagnostics}
                    onClick={handleDownloadDiagnostics}
                  >
                    {t("watchlists:runs.detail.downloadDiagnostics", "Download diagnostics")}
                  </Button>
                </div>
                {pendingDeliveryConfirmation && (
                  <Alert
                    variant="warning"
                    title={pendingDeliveryConfirmation.reason === "unknown"
                      ? t("watchlists:runs.detail.deliveryUnknown", "Previous delivery outcome is unknown")
                      : t("watchlists:runs.detail.repeatDelivery", "Request delivery again?")}
                    data-testid="unknown-delivery-confirm-alert"
                    action={{
                      label: "Retry anyway",
                      loading: retryingDelivery,
                      onClick: () =>
                        void handleRetryDelivery({
                          stage: pendingDeliveryConfirmation.stage,
                          confirmRepeat: true,
                          confirmUnknown: pendingDeliveryConfirmation.reason === "unknown"
                        })
                    }}
                    secondaryAction={{
                      label: t("common:cancel", "Cancel"),
                      onClick: () => setPendingDeliveryConfirmation(null)
                    }}
                  >
                    {t("watchlists:runs.detail.duplicateDelivery", "The previous delivery may have succeeded. Retrying could send a duplicate message.")}
                  </Alert>
                )}
              </div>
            </Alert>
          )}

          {Array.isArray(data?.filtered_sample) && data.filtered_sample.length > 0 && (
            <div className="mt-4 space-y-2">
              <div className="text-sm font-medium text-text">
                {t("watchlists:runs.detail.filteredSampleTitle", "Filtered item sample")}
              </div>
              <Alert
                variant="info"
                title={t(
                  "watchlists:runs.detail.filteredSampleSummary",
                  "Showing {{count}} recently filtered items for quick diagnosis.",
                  {
                    count: data.filtered_sample.length
                  }
                )}
              >
                {t(
                  "watchlists:runs.detail.filteredSampleHelp",
                  "Use this sample with filter tallies below to tune include/exclude rules."
                )}
              </Alert>
              <div className="space-y-2">
                {data.filtered_sample.map((sample, index) => {
                  const record = typeof sample === "object" && sample !== null
                    ? (sample as Record<string, unknown>)
                    : {}
                  const title =
                    typeof record.title === "string" && record.title.trim().length > 0
                      ? record.title
                      : typeof record.url === "string" && record.url.trim().length > 0
                        ? record.url
                        : t("watchlists:runs.detail.itemsUntitled", "Untitled")
                  const statusText =
                    typeof record.status === "string" && record.status.trim().length > 0
                      ? record.status
                      : "filtered"
                  return (
                    <div
                      key={String(record.id ?? `${index}`)}
                      className="rounded border border-border px-3 py-2 text-sm text-text"
                    >
                      <div className="font-medium text-text">{title}</div>
                      <div className="text-xs text-text-muted">
                        {t("watchlists:runs.detail.filteredSampleStatus", "Status: {{status}}", {
                          status: statusText
                        })}
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {data?.filter_tallies && Object.keys(data.filter_tallies).length > 0 && (
            <div className="mt-4">
              <div className="mb-2 flex items-center justify-between gap-2">
                <div className="text-sm font-medium">
                  {t("watchlists:runs.detail.filterMatches", "Filter Matches")}
                </div>
                <Button
                  size="small"
                  icon={<Download className="h-3.5 w-3.5" />}
                  onClick={handleExportTalliesCsv}
                  loading={exportingTalliesCsv}
                >
                  {t("watchlists:runs.detail.downloadTalliesCsv", "Download Tallies CSV")}
                </Button>
              </div>
              <div className="flex flex-wrap gap-2">
                {Object.entries(data.filter_tallies).map(([filter, count]) => (
                  <Badge key={filter} variant="secondary" size="sm">
                    {filter}: {count}
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </div>
      )
    },
    {
      key: "logs",
      label: t("watchlists:runs.detail.logs", "Logs"),
      children: (
        <div>
          {!runFinished && <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {hostedMode ? (
                pollingRunDetails && !detailsError && (
                  <Badge variant="success" size="sm">{t("watchlists:runs.autoRefreshing", "Auto-refreshing")}</Badge>
                )
              ) : (
                <Badge variant={tagColorToBadgeVariant(streamStateColorMap[streamState])} size="sm">
                  {t("watchlists:runs.detail.stream", "Live stream")}: {streamStateLabelMap[streamState]}
                </Badge>
              )}
              {lastStreamEventAt && (
                <span className="text-xs text-text-muted">
                  {t("watchlists:runs.detail.lastStreamEvent", "Last event {{time}}", {
                    time: formatRelativeTime(lastStreamEventAt, t, { compact: true })
                  })}
                </span>
              )}
            </div>
            <Switch
              aria-label={t("watchlists:runs.detail.stream", "Live stream")}
              checked={streamingEnabled}
              size="small"
              onChange={setStreamingEnabled}
              checkedChildren={t("watchlists:runs.detail.liveOn", "Live")}
              unCheckedChildren={t("watchlists:runs.detail.liveOff", "Off")}
            />
          </div>}
          {streamError && (
            <Alert
              variant="error"
              className="mb-3"
              title={t("watchlists:runs.detail.streamErrorTitle", "Stream error")}
            >
              {streamError}
            </Alert>
          )}
          {data?.truncated && (
            <Alert
              variant="warning"
              className="mb-3"
              title={t("watchlists:runs.detail.logsTruncated", "Logs truncated")}
            >
              {t("watchlists:runs.detail.logsTruncatedDesc", "Showing the most recent log output.")}
            </Alert>
          )}
          {data?.log_text ? (
            (() => {
              const allLines = data.log_text.split("\n")
              const normalizedQuery = logSearchQuery.trim().toLowerCase()
              const filteredLines = normalizedQuery
                ? allLines.filter((line) => line.toLowerCase().includes(normalizedQuery))
                : allLines
              return (
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 flex-1 min-w-[180px]">
                      <input
                        type="search"
                        value={logSearchQuery}
                        onChange={(e) => setLogSearchQuery(e.target.value)}
                        placeholder={t("watchlists:runs.detail.filterLogsPlaceholder", "Filter logs...")}
                        aria-label={t("watchlists:runs.detail.filterLogsAria", "Filter logs")}
                        data-testid="run-logs-search-input"
                        className="h-7 w-full max-w-xs rounded-md border border-border bg-surface px-2 text-xs text-text placeholder:text-text-subtle focus-visible:border-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
                      />
                      {normalizedQuery && (
                        <span className="text-xs text-text-muted tabular-nums" data-testid="run-logs-match-count">
                          {t("watchlists:runs.detail.logMatchCount", "{{matched}} / {{total}} lines", {
                            matched: filteredLines.length,
                            total: allLines.length
                          })}
                        </span>
                      )}
                    </div>
                    <Button
                      size="small"
                      icon={<Copy className="h-3.5 w-3.5" />}
                      onClick={() => void handleCopyLogs()}
                      data-testid="run-logs-copy-button"
                    >
                      {t("watchlists:runs.detail.copyLogs", "Copy logs")}
                    </Button>
                  </div>
                  <pre className="bg-bg text-text p-4 rounded-lg font-mono text-xs max-h-96 overflow-auto whitespace-pre-wrap border border-border">
                    {filteredLines.length > 0
                      ? filteredLines.join("\n")
                      : t("watchlists:runs.detail.noMatchingLogLines", "No matching log lines.")}
                  </pre>
                </div>
              )
            })()
          ) : data?.log_path ? (
            <div className="text-sm text-text-muted">
              {t("watchlists:runs.detail.logsPath", "Logs stored at {{path}}", { path: data.log_path })}
            </div>
          ) : (
            <Empty
              description={runFinished
                ? t("watchlists:runs.detail.noLogsKept", "This run did not keep a log. See Statistics for what each feed did.")
                : t("watchlists:runs.detail.noLogs", "No logs available")}
              image={Empty.PRESENTED_IMAGE_SIMPLE}
            />
          )}
        </div>
      )
    },
    {
      key: "items",
      label: t("watchlists:runs.detail.items", "Scraped Items"),
      children: (
        <div>
          {items.length === 0 && !itemsLoading ? (
            <Empty
              description={t("watchlists:runs.detail.noItems", "No items found")}
              image={Empty.PRESENTED_IMAGE_SIMPLE}
            />
          ) : (
            isConstrained ? (
              renderConstrainedItems()
            ) : (
              <div className="overflow-x-auto">
                <Table
                  dataSource={items}
                  columns={itemColumns}
                  rowKey="id"
                  scroll={{ x: "max-content" }}
                  aria-label={t("watchlists:runs.detail.itemsTableAria", "Run items table")}
                  loading={itemsLoading}
                  pagination={{
                    current: itemsPage,
                    pageSize: itemsPageSize,
                    total: itemsTotal,
                    showSizeChanger: true,
                    onChange: (page, size) => setItemsPagination({ runId, page, size })
                  }}
                  size="small"
                />
              </div>
            )
          )}
        </div>
      )
    }
  ]

  const runStatus = data ? String(data.status || "").toLowerCase() : ""

  return (
    <Drawer
      rootClassName="watchlists-portal"
      title={data
        ? monitorName
          ? t("watchlists:runs.detail.titleForMonitor", "{{monitor}}, run #{{id}}", { monitor: monitorName, id: data.id })
          : t("watchlists:runs.detail.titleForRun", "Run #{{id}}", { id: data.id })
        : t("watchlists:runs.detail.title", "Run Details")}
      extra={
        data && ["running", "pending", "queued"].includes(runStatus) ? (
          <Popconfirm
            title={t("watchlists:runs.cancelConfirm", "Cancel this run?")}
            okText={t("watchlists:runs.cancelRun", "Cancel run")}
            cancelText={t("common:cancel", "Cancel")}
            onConfirm={handleCancelRun}
          >
            <Button
              danger
              size="small"
              loading={cancelState === "cancelling"}
              aria-label={
                cancelState === "cancelling"
                  ? t("watchlists:runs.cancelling", "Cancelling...")
                  : cancelState === "failed-to-cancel"
                    ? t("watchlists:runs.cancelFailedRetry", "Cancel failed. Retry.")
                    : t("watchlists:runs.cancelRun", "Cancel run")
              }
            >
              {cancelState === "cancelling"
                ? t("watchlists:runs.cancelling", "Cancelling...")
                : cancelState === "failed-to-cancel"
                  ? t("watchlists:runs.cancelFailedRetry", "Cancel failed. Retry.")
                  : t("watchlists:runs.cancelRun", "Cancel run")}
            </Button>
          </Popconfirm>
        ) : data && (runStatus === "failed" || runStatus === "partial") ? (
          <Button
            size="small"
            type="primary"
            loading={retryingRun}
            aria-label={t("watchlists:runs.detail.retryRun", "Retry run")}
            onClick={handleRetryRun}
          >
            {t("watchlists:runs.detail.retryRun", "Retry run")}
          </Button>
        ) : undefined
      }
      placement="right"
      onClose={onClose}
      open={open}
      styles={{ wrapper: { width: isConstrained ? "100vw" : "min(760px, 100vw)" } }}
    >
      {loading ? (
        <div className="flex items-center justify-center py-12">
          <Spin size="large" />
        </div>
      ) : error ? (
        <RecoveryCallout
          state={getRecoveryStateForSeverity(error.severity)}
          title={error.title}
          message={error.description}
          primaryAction={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void detailsQuery.refetch()
          }}
        />
      ) : data ? (
        <>
          {hostedMode && detailsError && (
            <Alert variant="warning" className="mb-3" title={detailsError.title}>
              {detailsError.description}
              <Button size="small" loading={refreshingDetails} onClick={() => void refreshHostedRunSnapshot(data.id)}>
                {t("watchlists:errors.retry", "Retry")}
              </Button>
            </Alert>
          )}
          {hostedMode && !detailsError && !pollingRunDetails && awaitingCancelledRunStats(data) && (
            <Button size="small" className="mb-3" loading={refreshingDetails}
              onClick={() => void refreshHostedRunSnapshot(data.id)}>
              {t("common:refresh", "Refresh")}
            </Button>
          )}
          <Tabs items={tabItems} />
        </>
      ) : null}
    </Drawer>
  )
}
