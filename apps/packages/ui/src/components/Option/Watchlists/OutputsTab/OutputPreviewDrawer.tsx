import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Checkbox,
  Drawer,
  Empty,
  Modal,
  Segmented,
  Spin,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import {
  Download,
  ExternalLink,
  MessageSquare,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  ScrollText,
  X
} from "lucide-react"
import DOMPurify from "dompurify"
import { marked } from "marked"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives"
import { useInvalidateWatchlists, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useWatchlistsStore } from "@/store/watchlists"
import { useNavigate } from "react-router-dom"
import {
  dispatchWatchlistChatHandoff,
  getWatchlistChatTotalChars,
  WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD,
  type WatchlistChatHandoffPayload
} from "@/services/tldw/watchlist-chat-handoff"
import { mapWatchlistsError } from "../shared/watchlists-error"
import {
  downloadWatchlistOutput,
  getWatchlistRunAudio,
  getWatchlistRunBriefing,
  retryWatchlistBriefingStage
} from "@/services/watchlists"
import {
  createWatchlistArtifactObjectUrl,
  fetchWatchlistArtifactBlob,
  fetchWatchlistArtifactText,
  revokeWatchlistArtifactObjectUrl,
  type WatchlistArtifactErrorKind
} from "@/services/watchlists-artifacts"
import type {
  WatchlistBriefingProjection,
  WatchlistBriefingRetryStage,
  WatchlistOutput
} from "@/types/watchlists"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"
import { Badge } from "@/components/ui/primitives"
import { AudioProviderNotice } from "../shared/AudioProviderNotice"
import { tagColorToBadgeVariant } from "../shared/StatusTag"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import {
  type AudioArtifactSummary,
  getDeliveryStatusColor,
  getOutputArtifactLabel,
  getOutputFileExtension,
  getOutputAudioStatusSummary,
  getOutputDeliveryStatuses,
  getMergedOutputAudioStatusSummary,
  getOutputMimeType,
  getOutputTemplateName,
  getOutputTemplateVersion,
  isAudioOutput
} from "./outputMetadata"
import { ReportEvidencePanel } from "./ReportEvidencePanel"

const AUDIO_STATUS_POLL_INTERVAL_MS = 3000
const AUDIO_STATUS_POLLABLE = new Set(["pending", "queued", "running", "in_progress"])
const AUDIO_PROVIDER_NOTICE_STATUSES = new Set([
  "failed",
  "error",
  "dead",
  "enqueue_failed",
  "configuration_required"
])
const SENSITIVE_AUDIO_ERROR_VALUE_PATTERN =
  /\b(authorization|x-api-key|api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|token|secret|password)\b\s*[:=]\s*("[^"]+"|'[^']+'|[^\s,;)}\]]+)/gi
const BEARER_AUDIO_ERROR_VALUE_PATTERN = /\bBearer\s+[A-Za-z0-9._~+/=-]+/gi

const sanitizeAudioErrorMessage = (error: string): string =>
  sanitizeServerErrorMessage(error, "Audio generation failed")
    .replace(BEARER_AUDIO_ERROR_VALUE_PATTERN, "Bearer [REDACTED]")
    .replace(SENSITIVE_AUDIO_ERROR_VALUE_PATTERN, "$1=[REDACTED]")

const formatClock = (seconds: number): string => {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00"
  const whole = Math.floor(seconds)
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`
}

const STAGE_RETRY_LABELS: Partial<Record<WatchlistBriefingRetryStage, string>> = {
  render_text: "generating report",
  persist_text: "saving report",
  compose_audio_script: "composing audio script",
  persist_audio_script: "saving audio script",
  generate_audio: "generating audio",
  persist_audio: "saving audio",
  "deliver:email": "email delivery",
  "deliver:chatbook": "chatbook delivery"
}

type UnknownDeliveryConfirmState = {
  adapter: "email" | "chatbook"
  stageName: WatchlistBriefingRetryStage
  runId: number
  destinationLabel: string
}

interface OutputPreviewDrawerProps {
  returnFocusRef?: React.RefObject<HTMLElement | null>
  output: WatchlistOutput | null | undefined
  open: boolean
  onClose: () => void
}

const useSafeNavigate = () => {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

export const OutputPreviewDrawer: React.FC<OutputPreviewDrawerProps> = ({
  output,
  open,
  returnFocusRef,
  onClose
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const tRef = useRef(t)
  tRef.current = t
  const navigate = useSafeNavigate()
  const { isConstrained } = useWatchlistsViewport()
  const invalidateWatchlists = useInvalidateWatchlists()
  const [modalApi, modalContextHolder] = Modal.useModal()

  const [viewMode, setViewMode] = useState<"rendered" | "source">("rendered")
  const [activeTab, setActiveTab] = useState<"report" | "evidence" | "delivery">("report")
  const tabButtonRefs = useRef<Partial<Record<"report" | "evidence" | "delivery", HTMLButtonElement | null>>>({})
  const [chatHandoffBusy, setChatHandoffBusy] = useState(false)

  // Accessible audio playback state
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const [playing, setPlaying] = useState(false)
  const [hasPlayed, setHasPlayed] = useState(false)
  const [audioPlaybackError, setAudioPlaybackError] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [duration, setDuration] = useState(0)
  const [playbackRate, setPlaybackRate] = useState<number>(1)

  // Inline script review modal state
  const [scriptOpen, setScriptOpen] = useState(false)
  const [scriptLoading, setScriptLoading] = useState(false)
  const [scriptText, setScriptText] = useState("")
  const [scriptErrorKind, setScriptErrorKind] = useState<WatchlistArtifactErrorKind | null>(null)
  const scriptAbortRef = useRef<AbortController | null>(null)

  // Per-stage retry state
  const [retryingStage, setRetryingStage] = useState<WatchlistBriefingRetryStage | null>(null)
  const [unknownDeliveryConfirm, setUnknownDeliveryConfirm] =
    useState<UnknownDeliveryConfirmState | null>(null)
  const [unknownDeliveryAcknowledged, setUnknownDeliveryAcknowledged] = useState(false)

  const outputIsAudio = useMemo(() => isAudioOutput(output), [output])
  const normalizedFormat = useMemo(
    () => String(output?.format || "").trim().toLowerCase(),
    [output?.format]
  )
  const isMarkdownFormat = normalizedFormat === "md" || normalizedFormat === "markdown"
  const isHtmlFormat = normalizedFormat === "html"
  const supportsRenderedToggle = !outputIsAudio && (isHtmlFormat || isMarkdownFormat)

  const outputId = open ? output?.id : undefined
  const mimeType = output ? getOutputMimeType(output.format) : undefined
  const previewQuery = useWatchlistsQuery<string | Blob>(
    "output-preview",
    { outputId, mimeType, audio: outputIsAudio },
    ({ signal }) => outputIsAudio
      ? fetchWatchlistArtifactBlob(`/api/v1/watchlists/outputs/${outputId}/download`, { mimeType, signal })
      : downloadWatchlistOutput(outputId!, signal),
    { enabled: outputId != null, gcTime: outputIsAudio ? 0 : undefined }
  )
  const content = typeof previewQuery.data === "string" ? previewQuery.data : null
  const audioBlob = previewQuery.data instanceof Blob ? previewQuery.data : null
  const [audioArtifact, setAudioArtifact] = useState<{ blob: Blob; url: string } | null>(null)
  const audioObjectUrl = audioArtifact?.blob === audioBlob ? audioArtifact?.url : null
  const loading = previewQuery.isLoading
  const restoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const closeButtonRef = useRef<HTMLButtonElement | null>(null)
  const wasOpenRef = useRef(false)

  const runId = output?.run_id
  const canQueryBriefing =
    open && runId != null && typeof getWatchlistRunBriefing === "function"
  const briefingQuery = useWatchlistsQuery<WatchlistBriefingProjection | null>(
    "run-briefing",
    { runId },
    ({ signal }) => getWatchlistRunBriefing(runId!, signal),
    { enabled: canQueryBriefing }
  )
  const briefing = canQueryBriefing ? (briefingQuery.data ?? null) : null

  const metadataAudioSummary = useMemo(() => {
    return getOutputAudioStatusSummary(output?.metadata)
  }, [output?.metadata])
  const isPollable = (status: string, taskId: unknown) => {
    const normalized = status.toLowerCase()
    return AUDIO_STATUS_POLLABLE.has(normalized) || (normalized === "unknown" && Boolean(taskId))
  }
  const fetchAudioStatus = open && !outputIsAudio && runId != null &&
    metadataAudioSummary.requested && isPollable(metadataAudioSummary.status, metadataAudioSummary.taskId)

  const liveAudioQuery = useWatchlistsQuery("run-audio", { runId, taskId: metadataAudioSummary.taskId }, ({ signal }) =>
    getWatchlistRunAudio(runId!, signal), {
      enabled: fetchAudioStatus,
      refetchInterval: (query) => {
        if (!fetchAudioStatus) return false
        if (query.state.error) return AUDIO_STATUS_POLL_INTERVAL_MS
        const status = query.state.data
        return status && isPollable(status.status || "", status.task_id)
          ? AUDIO_STATUS_POLL_INTERVAL_MS
          : false
      }
    }
  )
  const liveAudioStatus = fetchAudioStatus ? liveAudioQuery.data : null
  const audioSummary = useMemo(() => {
    return getMergedOutputAudioStatusSummary(output?.metadata, liveAudioStatus)
  }, [liveAudioStatus, output?.metadata])
  const audioErrorMessage = useMemo(() => {
    return audioSummary.error ? sanitizeAudioErrorMessage(audioSummary.error) : null
  }, [audioSummary.error])

  const scriptDownloadUrl = useMemo(() => {
    const fromSummary = audioSummary.scriptArtifact?.downloadUrl
    if (fromSummary) return fromSummary
    const fromBriefing = briefing?.audio?.script_artifact?.download_url
    return typeof fromBriefing === "string" && fromBriefing.trim() ? fromBriefing.trim() : undefined
  }, [audioSummary.scriptArtifact?.downloadUrl, briefing?.audio?.script_artifact?.download_url])

  const scriptTitle =
    audioSummary.scriptArtifact?.label ||
    briefing?.audio?.script_artifact?.title ||
    t("watchlists:overview.latest.script", "Audio script")

  const canChatAboutOutput = useMemo(() => {
    if (!output) return false
    if (outputIsAudio) {
      return Boolean(scriptDownloadUrl || output.media_item_id != null)
    }
    return Boolean(content)
  }, [content, output, outputIsAudio, scriptDownloadUrl])

  const confirmAndDispatchChatHandoff = useCallback(
    async (payload: WatchlistChatHandoffPayload) => {
      const totalChars = getWatchlistChatTotalChars(payload)
      const execute = async () => {
        await dispatchWatchlistChatHandoff(payload, navigate)
      }

      if (totalChars > WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD) {
        await new Promise<void>((resolve) => {
          modalApi.confirm({
            rootClassName: "watchlists-portal",
            title: t(
              "watchlists:outputs.chatLargeContentTitle",
              "Large report context"
            ),
            content: t(
              "watchlists:outputs.chatLargeContentDescription",
              "This report contains {{characters}} characters, which may exceed your model context window. Continue to Chat?",
              { characters: totalChars.toLocaleString() }
            ),
            okText: t("watchlists:outputs.chatContinue", "Continue to Chat"),
            cancelText: t("common:cancel", "Cancel"),
            onOk: async () => {
              try {
                await execute()
              } finally {
                resolve()
              }
            },
            onCancel: () => resolve()
          })
        })
        return
      }

      await execute()
    },
    [modalApi, navigate, t]
  )

  const handleChatAboutOutput = useCallback(async () => {
    if (!output || !canChatAboutOutput || chatHandoffBusy) return
    setChatHandoffBusy(true)
    try {
      let resolvedContent = content || undefined
      if (outputIsAudio && !resolvedContent && scriptDownloadUrl) {
        if (scriptText.trim()) {
          resolvedContent = scriptText
        } else if (typeof fetchWatchlistArtifactText === "function") {
          try {
            const fetchedScript = await fetchWatchlistArtifactText(scriptDownloadUrl)
            if (fetchedScript.trim()) {
              resolvedContent = fetchedScript
            }
          } catch {
            // Fall back to media_item_id / title handoff if script text is unavailable.
          }
        }
      }

      const returnParams = new URLSearchParams()
      returnParams.set("tab", "reports")
      const currentWatchlistId = useWatchlistsStore.getState().selectedWatchlistId
      if (currentWatchlistId != null) {
        returnParams.set("watchlist", String(currentWatchlistId))
      }
      returnParams.set("output_id", String(output.id))
      returnParams.set("open_output", "1")
      const payload: WatchlistChatHandoffPayload = {
        articles: [
          {
            title: output.title || `Output #${output.id}`,
            content: resolvedContent,
            sourceType: "output",
            mediaId: output.media_item_id ?? undefined
          }
        ],
        mediaId: output.media_item_id ?? undefined,
        returnPath: `/watchlists?${returnParams.toString()}`
      }

      await confirmAndDispatchChatHandoff(payload)
    } finally {
      setChatHandoffBusy(false)
    }
  }, [
    canChatAboutOutput,
    confirmAndDispatchChatHandoff,
    content,
    output,
    outputIsAudio,
    scriptDownloadUrl,
    scriptText
  ])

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
      const launch = restoreFocusTargetRef.current
      restoreFocusToElement(launch?.isConnected && launch !== document.body ? launch : returnFocusRef?.current ?? null)
    }
  }, [open, returnFocusRef])

  const artifactErrorMessage = useCallback((artifactError: unknown) => {
    const translate = tRef.current
    const kind = (artifactError as { kind?: string } | null)?.kind
    if (kind === "missing") {
      return translate("watchlists:outputs.artifactMissing", "This artifact is no longer available")
    }
    if (kind === "auth") {
      return translate("watchlists:outputs.artifactAuthError", "Artifact access was denied. Check your sign-in.")
    }
    return translate(
      "watchlists:outputs.artifactAccessError",
      "Artifact access failed. Check your sign-in and server connection."
    )
  }, [])

  const previewErrorMapped = previewQuery.error && !outputIsAudio
    ? mapWatchlistsError(previewQuery.error, {
        t,
        context: t("watchlists:outputs.previewContext", "report preview"),
        fallbackMessage: t("watchlists:outputs.previewError", "Failed to load report content"),
        operationLabel: t("watchlists:errors.operation.load", "load")
      })
    : null
  const error = previewQuery.error
    ? outputIsAudio
      ? artifactErrorMessage(previewQuery.error)
      : previewErrorMapped?.description || previewErrorMapped?.title || t("watchlists:outputs.previewError", "Failed to load report content")
    : null

  useEffect(() => {
    if (!audioBlob) {
      setAudioArtifact(null)
      setPlaying(false)
      setHasPlayed(false)
      setElapsed(0)
      setDuration(0)
      setAudioPlaybackError(false)
      return
    }
    const url = createWatchlistArtifactObjectUrl(audioBlob)
    setAudioArtifact({ blob: audioBlob, url })
    return () => revokeWatchlistArtifactObjectUrl(url)
  }, [audioBlob])

  useEffect(() => {
    if (!open || !outputId) {
      setViewMode("rendered")
      setActiveTab("report")
      setPlaybackRate(1)
      setScriptOpen(false)
      setScriptText("")
      setScriptErrorKind(null)
      setUnknownDeliveryConfirm(null)
      setUnknownDeliveryAcknowledged(false)
      scriptAbortRef.current?.abort()
    }
  }, [open, outputId])

  useEffect(() => {
    setActiveTab("report")
  }, [outputId])

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate
    }
  }, [playbackRate, audioObjectUrl])

  const handleSkipAudio = (deltaSeconds: number) => {
    const audio = audioRef.current
    const current = audio ? audio.currentTime : elapsed
    const maxTime = duration > 0 ? duration : Number.isFinite(audio?.duration) ? Number(audio?.duration) : Infinity
    const next = Math.max(0, Math.min(maxTime, current + deltaSeconds))
    if (audio) {
      audio.currentTime = next
    }
    setElapsed(next)
  }

  useEffect(() => {
    return () => {
      scriptAbortRef.current?.abort()
    }
  }, [])

  const handleTogglePlayback = async () => {
    const audio = audioRef.current
    if (!audio) return
    if (playing) {
      audio.pause()
      return
    }
    setAudioPlaybackError(false)
    try {
      await audio.play()
    } catch {
      setAudioPlaybackError(true)
    }
  }

  const handleReviewScript = async () => {
    if (!scriptDownloadUrl || typeof fetchWatchlistArtifactText !== "function") return
    scriptAbortRef.current?.abort()
    const controller = new AbortController()
    scriptAbortRef.current = controller
    setScriptOpen(true)
    setScriptLoading(true)
    setScriptText("")
    setScriptErrorKind(null)
    try {
      const text = await fetchWatchlistArtifactText(scriptDownloadUrl, {
        signal: controller.signal
      })
      if (controller.signal.aborted) return
      setScriptText(text)
    } catch (err) {
      if (controller.signal.aborted || (err as { name?: string } | null)?.name === "AbortError") {
        return
      }
      setScriptErrorKind((err as { kind?: WatchlistArtifactErrorKind } | null)?.kind || "network")
    } finally {
      if (!controller.signal.aborted) {
        setScriptLoading(false)
      }
    }
  }

  const handleRetryStage = useCallback(
    async (
      targetRunId: number,
      stage: WatchlistBriefingRetryStage,
      options?: { confirm_unknown_delivery_retry?: boolean }
    ) => {
      if (typeof retryWatchlistBriefingStage !== "function") return
      setRetryingStage(stage)
      try {
        await retryWatchlistBriefingStage(targetRunId, stage, options)
        message.success(
          t("watchlists:outputs.stageRetryQueued", "Retry started for {{stage}}.", {
            stage: STAGE_RETRY_LABELS[stage] || stage.replaceAll("_", " ")
          })
        )
        void invalidateWatchlists("run-briefing", "run-audio", "outputs", "overview")
      } catch (err) {
        message.error(
          sanitizeServerErrorMessage(
            err,
            t("watchlists:outputs.stageRetryError", "Failed to retry stage.")
          )
        )
      } finally {
        setRetryingStage(null)
      }
    },
    [invalidateWatchlists, t]
  )

  const retryableArtifactStages = useMemo(() => {
    if (!briefing?.stages) return []
    return Object.entries(briefing.stages)
      .filter(
        ([stageName, stage]) =>
          !stageName.startsWith("deliver:") &&
          stage.retryable === true &&
          ["failed", "cancelled"].includes(stage.status)
      )
      .map(([stageName]) => stageName as WatchlistBriefingRetryStage)
  }, [briefing])

  const retryableDeliveryStages = useMemo(() => {
    if (!briefing?.stages) return []
    return (["email", "chatbook"] as const).flatMap((adapter) => {
      const stageName = `deliver:${adapter}` as WatchlistBriefingRetryStage
      const stage = briefing.stages[stageName]
      if (!stage) return []
      const outcome = stage.outcome || stage.status
      const isUnknown = outcome === "unknown"
      const canRetry =
        isUnknown || (stage.retryable === true && ["failed", "cancelled"].includes(stage.status))
      if (!canRetry) return []
      return [{ adapter, stageName, outcome, isUnknown }]
    })
  }, [briefing])

  const showAudioProviderNotice = useMemo(() => {
    if (!navigate) return false
    if (AUDIO_PROVIDER_NOTICE_STATUSES.has(audioSummary.status.toLowerCase())) {
      return true
    }
    const audioStageFailed =
      briefing?.stages?.generate_audio?.status === "failed" ||
      briefing?.stages?.compose_audio_script?.status === "failed"
    return Boolean(audioStageFailed)
  }, [audioSummary.status, briefing?.stages, navigate])

  // Handle download — reuse already-fetched audioBlob / text content when available
  const handleDownload = async () => {
    if (!output) return
    try {
      const resolvedMimeType = getOutputMimeType(output.format)
      const blob = outputIsAudio
        ? audioBlob ??
          (await fetchWatchlistArtifactBlob(`/api/v1/watchlists/outputs/${output.id}/download`, {
            mimeType: resolvedMimeType
          }))
        : new Blob(
            [content != null ? content : await downloadWatchlistOutput(output.id)],
            { type: resolvedMimeType }
          )
      const url = createWatchlistArtifactObjectUrl(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = `${output.title || `output-${output.id}`}.${getOutputFileExtension(output)}`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      revokeWatchlistArtifactObjectUrl(url)
      message.success(t("watchlists:outputs.downloaded", "Output downloaded"))
    } catch (err) {
      console.error("Failed to download output:", err)
      message.error(outputIsAudio
        ? artifactErrorMessage(err)
        : t("watchlists:outputs.downloadError", "Failed to download output"))
    }
  }

  const sanitizedHtml = useMemo(() => {
    if (!content) return null
    return DOMPurify.sanitize(content, { USE_PROFILES: { html: true } })
  }, [content])

  const sanitizedMarkdownHtml = useMemo(() => {
    if (!content || !isMarkdownFormat) return null
    const rendered = marked.parse(content)
    return DOMPurify.sanitize(String(rendered), { USE_PROFILES: { html: true } })
  }, [content, isMarkdownFormat])

  const deliveryStatuses = useMemo(() => {
    return getOutputDeliveryStatuses(output?.metadata)
  }, [output?.metadata])

  const templateName = useMemo(() => {
    return getOutputTemplateName(output?.metadata)
  }, [output?.metadata])

  const templateVersion = useMemo(() => {
    return getOutputTemplateVersion(output?.metadata)
  }, [output?.metadata])
  const artifactLabel = useMemo(() => {
    return getOutputArtifactLabel(output)
  }, [output])
  const hasReportEvidenceMetadata = useMemo(() => {
    const metadata = output?.metadata
    if (!metadata || typeof metadata !== "object" || Array.isArray(metadata)) {
      return false
    }
    return (
      "report_snapshot_path" in metadata ||
      "report_readiness" in metadata ||
      "report_schema_version" in metadata
    )
  }, [output?.metadata])

  const hasDiagnostics = Boolean(
    audioSummary.taskId ||
      audioSummary.queueName ||
      output?.chatbook_path ||
      output?.storage_path
  )

  // Open in new tab (for HTML)
  const handleOpenInNewTab = () => {
    if (!content || !isHtmlFormat) return
    // Never fall back to raw `content`: when DOMPurify strips everything it
    // returns "", and re-injecting unsanitized HTML into the same-origin
    // blob: tab would reintroduce the XSS.
    const safeHtml = sanitizedHtml || ""
    const blob = new Blob([safeHtml], { type: "text/html" })
    const url = URL.createObjectURL(blob)
    window.open(url, "_blank")
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const renderDiagnosticsDisclosure = () => {
    if (!hasDiagnostics) return null
    return (
      <details
        className="rounded border border-border/70 bg-bg/50 px-2.5 py-1.5 text-xs text-text-muted"
        data-testid="output-preview-diagnostics"
      >
        <summary className="cursor-pointer select-none font-medium text-text-muted">
          {t("watchlists:outputs.diagnosticsLabel", "Diagnostics")}
        </summary>
        <div className="mt-2 space-y-1">
          {audioSummary.taskId && (
            <div>
              {t("watchlists:outputs.audioTaskId", "Task: {{taskId}}", {
                taskId: audioSummary.taskId
              })}
            </div>
          )}
          {audioSummary.queueName && (
            <div>
              {t("watchlists:outputs.audioQueueName", "Queue: {{queue}}", {
                queue: audioSummary.queueName
              })}
            </div>
          )}
          {output?.chatbook_path && (
            <div>
              {t("watchlists:outputs.chatbookPath", "Chatbook")}: {output.chatbook_path}
            </div>
          )}
          {output?.storage_path && (
            <div>
              {t("watchlists:outputs.storagePath", "Stored file")}: {output.storage_path}
            </div>
          )}
        </div>
      </details>
    )
  }

  const renderStageRetryControls = () => {
    if (!runId || (retryableArtifactStages.length === 0 && retryableDeliveryStages.length === 0)) {
      return null
    }
    return (
      <div className="space-y-2 border-t border-border pt-2" data-testid="output-preview-stage-retries">
        <div className="text-xs font-medium text-text">
          {t("watchlists:outputs.stageRecoveryLabel", "Stage recovery")}
        </div>
        <div className="flex flex-wrap gap-2">
          {retryableArtifactStages.map((stageName) => (
            <Button
              key={stageName}
              size="small"
              danger
              icon={<RotateCcw className="h-3.5 w-3.5" aria-hidden />}
              loading={retryingStage === stageName}
              onClick={() => void handleRetryStage(runId, stageName)}
              data-testid={`output-preview-retry-${stageName}`}
            >
              {t("watchlists:overview.latest.actions.retryStage", "Retry {{stage}}", {
                stage: STAGE_RETRY_LABELS[stageName] || stageName.replaceAll("_", " ")
              })}
            </Button>
          ))}
          {retryableDeliveryStages.map(({ adapter, stageName, isUnknown }) => (
            <Button
              key={stageName}
              size="small"
              danger={!isUnknown}
              icon={<RotateCcw className="h-3.5 w-3.5" aria-hidden />}
              loading={retryingStage === stageName}
              data-testid={`output-preview-retry-${stageName}`}
              onClick={() => {
                if (!isUnknown) {
                  void handleRetryStage(runId, stageName)
                  return
                }
                const destination = briefing?.delivery?.[adapter]
                const destinationLabel =
                  adapter === "email"
                    ? t("watchlists:overview.latest.delivery.recipientCount", "{{count}} recipients", {
                        count: destination?.recipient_count || 0
                      })
                    : t("watchlists:overview.latest.delivery.chatbookDestination", "Chatbook")
                setUnknownDeliveryAcknowledged(false)
                setUnknownDeliveryConfirm({
                  adapter,
                  stageName,
                  runId,
                  destinationLabel
                })
              }}
            >
              {isUnknown
                ? t("watchlists:overview.latest.delivery.reviewRetry", "Review and retry")
                : t("watchlists:outputs.retryDeliveryAdapter", "Retry {{adapter}} delivery", {
                    adapter
                  })}
            </Button>
          ))}
        </div>
      </div>
    )
  }

  const renderAudioArtifactGraph = () => {
    if (!audioSummary.requested && !showAudioProviderNotice && !scriptDownloadUrl) return null

    const downloadArtifact = async (
      artifact: AudioArtifactSummary,
      fallbackExtension: "md" | "mp3"
    ) => {
      if (!artifact.downloadUrl) return
      try {
        const blob = await fetchWatchlistArtifactBlob(artifact.downloadUrl, {})
        const url = createWatchlistArtifactObjectUrl(blob)
        const anchor = document.createElement("a")
        anchor.href = url
        const baseName = artifact.displayName || artifact.label
        anchor.download = /\.[^./\\]+$/.test(baseName)
          ? baseName
          : `${baseName}.${fallbackExtension}`
        document.body.appendChild(anchor)
        anchor.click()
        anchor.remove()
        revokeWatchlistArtifactObjectUrl(url)
      } catch (artifactError) {
        message.error(artifactErrorMessage(artifactError))
      }
    }

    const renderArtifact = (
      artifact: AudioArtifactSummary,
      key: string,
      fallbackExtension: "md" | "mp3"
    ) => (
      <div key={key}>
        <div className="font-medium text-text">{artifact.label}</div>
        {artifact.displayName ? <div>{artifact.displayName}</div> : null}
        {artifact.downloadUrl ? (
          <Button
            type="link"
            className="min-h-11 p-0"
            aria-label={t("watchlists:accessibilityHardening.output.download", "Download {{title}}", {
              title: artifact.label
            })}
            onClick={() => void downloadArtifact(artifact, fallbackExtension)}
          >
            {t("watchlists:outputs.download", "Download")}
          </Button>
        ) : null}
      </div>
    )

    return (
      <div className="space-y-2" data-testid="output-preview-audio-artifacts">
        {audioSummary.requested && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="text-sm font-medium text-text">
              {t("watchlists:outputs.audioArtifactsLabel", "Audio artifacts")}
            </div>
            <Badge variant={tagColorToBadgeVariant(audioSummary.statusColor)} size="sm">{audioSummary.statusLabel}</Badge>
            {audioSummary.stale && (
              <Badge variant="warning" size="sm">{t("watchlists:outputs.audioStale", "Stale")}</Badge>
            )}
          </div>
        )}
        {showAudioProviderNotice && <AudioProviderNotice />}
        {audioSummary.supersededBy && (
          <div className="text-xs text-warn">
            {t("watchlists:outputs.audioSupersededBy", "Superseded by {{requestId}}", {
              requestId: audioSummary.supersededBy
            })}
          </div>
        )}
        {audioSummary.fallbackReason && (
          <div className="text-xs text-warn">
            {t("watchlists:outputs.audioFallback", "Fallback: {{reason}}", {
              reason: audioSummary.fallbackReason
            })}
          </div>
        )}
        {audioErrorMessage && (
          <div className="text-xs text-danger">
            {t("watchlists:outputs.audioError", "Error: {{error}}", {
              error: audioErrorMessage
            })}
          </div>
        )}
        {scriptDownloadUrl && !(outputIsAudio && Boolean(audioObjectUrl)) && (
          <div>
            <Button
              size="small"
              icon={<ScrollText className="h-3.5 w-3.5" aria-hidden />}
              onClick={() => void handleReviewScript()}
              data-testid="output-preview-review-script"
            >
              {t("watchlists:overview.latest.actions.reviewScript", "Review script")}
            </Button>
          </div>
        )}
        {audioSummary.requested && (
          <div className={`grid grid-cols-1 gap-2 text-xs text-text-muted ${isConstrained ? "" : "sm:grid-cols-2"}`}>
            {audioSummary.scriptArtifact && (
              renderArtifact(audioSummary.scriptArtifact, "script", "md")
            )}
            {audioSummary.speakerArtifacts.map((artifact, index) => (
              renderArtifact(artifact, `${artifact.speakerId || artifact.label}-${index}`, "mp3")
            ))}
            {audioSummary.finalArtifact && (
              renderArtifact(audioSummary.finalArtifact, "final", "mp3")
            )}
          </div>
        )}
      </div>
    )
  }

  const renderCompactProvenanceStrip = () => {
    if (!output) return null
    return (
      <div
        className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface px-3 py-2 text-xs text-text-muted"
        data-testid="output-preview-provenance"
      >
        <span>
          {t(
            "watchlists:outputs.provenanceDescription",
            "Monitor #{{job}} • Run #{{run}} • Artifact: {{artifact}}",
            {
              job: output.job_id,
              run: output.run_id,
              artifact: artifactLabel
            }
          )}
          {(templateName || templateVersion) && (
            <>
              {" • "}
              {templateName || t("watchlists:outputs.templateUnknown", "Unknown")}
              {templateVersion ? ` v${templateVersion}` : ""}
            </>
          )}
        </span>
        {(retryableArtifactStages.length > 0 || retryableDeliveryStages.length > 0) && (
          <Badge variant="danger" size="sm">
            {t("watchlists:outputs.stageRecoveryAvailable", "Stage recovery available")}
          </Badge>
        )}
      </div>
    )
  }

  const renderMetadataCard = () => {
    if (!output) return null
    return (
      <div className="rounded-lg border border-border p-3 space-y-2 bg-surface">
        {(templateName || templateVersion) && (
          <div className="text-sm text-text">
            <span className="font-medium">
              {t("watchlists:outputs.templateLabel", "Template")}:
            </span>{" "}
            {templateName || t("watchlists:outputs.templateUnknown", "Unknown")}
            {templateVersion ? ` v${templateVersion}` : ""}
          </div>
        )}
        {deliveryStatuses.length > 0 && (
          <div className="space-y-1">
            <div className="text-sm font-medium text-text">
              {t("watchlists:outputs.deliveryStatusLabel", "Delivery status")}
            </div>
            <div className="flex flex-wrap gap-1">
              {deliveryStatuses.map((delivery, index) => (
                <Tooltip
                  key={`${delivery.channel}-${delivery.status}-${index}`}
                  title={delivery.detail}
                >
                  <Badge variant={tagColorToBadgeVariant(getDeliveryStatusColor(delivery.status))} size="sm">
                    {delivery.channel}: {delivery.status}
                  </Badge>
                </Tooltip>
              ))}
            </div>
          </div>
        )}
        {renderAudioArtifactGraph()}
        {renderStageRetryControls()}
        {renderDiagnosticsDisclosure()}
      </div>
    )
  }

  const renderDrawerTabs = () => {
    const hasStageIssues =
      retryableArtifactStages.length > 0 || retryableDeliveryStages.length > 0
    const tabs: Array<{ key: "report" | "evidence" | "delivery"; label: string; badge?: string | number }> = [
      {
        key: "report",
        label: outputIsAudio
          ? t("watchlists:outputs.tabs.audio", "Audio")
          : t("watchlists:outputs.tabs.report", "Report")
      },
      ...(hasReportEvidenceMetadata
        ? [
            {
              key: "evidence" as const,
              label: t("watchlists:outputs.tabs.evidence", "Evidence")
            }
          ]
        : []),
      {
        key: "delivery",
        label: t("watchlists:outputs.tabs.deliveryStages", "Delivery & Stages"),
        badge: hasStageIssues
          ? retryableArtifactStages.length + retryableDeliveryStages.length
          : undefined
      }
    ]
    const handleTabKeyDown = (
      event: React.KeyboardEvent<HTMLButtonElement>,
      index: number
    ) => {
      if (tabs.length === 0) return
      let nextIndex: number | null = null
      if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        nextIndex = (index + 1) % tabs.length
      } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        nextIndex = (index - 1 + tabs.length) % tabs.length
      } else if (event.key === "Home") {
        nextIndex = 0
      } else if (event.key === "End") {
        nextIndex = tabs.length - 1
      }
      if (nextIndex == null) return
      event.preventDefault()
      const nextTab = tabs[nextIndex]
      if (!nextTab) return
      setActiveTab(nextTab.key)
      tabButtonRefs.current[nextTab.key]?.focus()
    }
    return (
      <div
        role="tablist"
        aria-label={t("watchlists:outputs.tabs.aria", "Report sections")}
        className="flex flex-wrap items-center gap-1 border-b border-border pb-2"
        data-testid="output-preview-tabs"
      >
        {tabs.map((tab, index) => {
          const selected = activeTab === tab.key
          return (
            <button
              key={tab.key}
              ref={(el) => {
                tabButtonRefs.current[tab.key] = el
              }}
              id={`output-preview-tab-${tab.key}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={`output-preview-panel-${tab.key}`}
              tabIndex={selected ? 0 : -1}
              data-testid={`output-preview-tab-${tab.key}`}
              onClick={() => setActiveTab(tab.key)}
              onKeyDown={(event) => handleTabKeyDown(event, index)}
              className={`inline-flex min-h-9 items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                selected
                  ? "bg-primary/10 text-primary"
                  : "text-text-muted hover:bg-surface2 hover:text-text"
              }`}
            >
              <span>{tab.label}</span>
              {tab.badge != null && (
                <span className="rounded-full bg-danger/15 px-1.5 py-0.5 text-xs font-semibold text-danger">
                  {tab.badge}
                </span>
              )}
            </button>
          )
        })}
      </div>
    )
  }

  const playbackLabel = playing
    ? t("watchlists:overview.latest.playback.pause", "Pause")
    : hasPlayed
      ? t("watchlists:overview.latest.playback.resume", "Resume")
      : t("watchlists:overview.latest.playback.play", "Play")

  const handleDrawerAfterOpenChange = useCallback((isOpen: boolean) => {
    if (isOpen) closeButtonRef.current?.focus()
  }, [])

  const displayTitle = output?.title || t("watchlists:outputs.preview", "Output Preview")

  return (
    <>
      {modalContextHolder}
      <Drawer
        rootClassName="watchlists-portal"
        title={displayTitle}
        placement="right"
        onClose={onClose}
        open={open}
        closable={false}
        size={isConstrained ? "100%" : "min(100vw, 48rem)"}
        afterOpenChange={handleDrawerAfterOpenChange}
        extra={
          <div className="flex items-center gap-2">
            {isHtmlFormat && (
              <Tooltip title={t("watchlists:outputs.openInNewTab", "Open in new tab")}>
                <Button
                  type="text"
                  icon={<ExternalLink className="h-4 w-4" aria-hidden />}
                  onClick={handleOpenInNewTab}
                  disabled={!content}
                  className="min-h-11 min-w-11"
                  aria-label={t("watchlists:accessibilityHardening.output.openNewTab", "Open {{title}} in new tab", {
                    title: displayTitle
                  })}
                />
              </Tooltip>
            )}
            <Tooltip title={t("watchlists:outputs.chatAbout", "Chat about this")}>
              <Button
                type="text"
                icon={<MessageSquare className="h-4 w-4" aria-hidden />}
                onClick={() => void handleChatAboutOutput()}
                disabled={!canChatAboutOutput}
                loading={chatHandoffBusy}
                data-testid="watchlists-output-chat-about"
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:accessibilityHardening.output.chat", "Chat about {{title}}", {
                  title: displayTitle
                })}
              />
            </Tooltip>
            <Tooltip title={t("watchlists:outputs.download", "Download")}>
              <Button
                type="text"
                icon={<Download className="h-4 w-4" aria-hidden />}
                onClick={handleDownload}
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:accessibilityHardening.output.download", "Download {{title}}", {
                  title: displayTitle
                })}
              />
            </Tooltip>
            <Tooltip title={t("common:close", "Close")}>
              <Button
                ref={closeButtonRef}
                onKeyDown={event => {
                  if (event.key !== "Escape") return
                  event.stopPropagation()
                  onClose()
                }}
                type="text"
                icon={<X className="h-4 w-4" aria-hidden />}
                onClick={onClose}
                className="min-h-11 min-w-11"
                aria-label={t("watchlists:accessibilityHardening.output.close", "Close preview: {{title}}", {
                  title: displayTitle
                })}
              />
            </Tooltip>
          </div>
        }
      >
        {loading ? (
          <div className="flex items-center justify-center py-12">
            <Spin size="large" />
          </div>
        ) : error ? (
          <Alert
            variant="error"
            title={
              previewErrorMapped?.title ||
              t("watchlists:outputs.previewError", "Failed to load report content")
            }
            action={{
              label: t("common:retry", "Retry"),
              onClick: () => void previewQuery.refetch()
            }}
          >
            {error}
          </Alert>
        ) : outputIsAudio ? (
          <div className="space-y-4">
            {renderCompactProvenanceStrip()}
            {renderDrawerTabs()}

            {activeTab === "report" && (
              <div
                id="output-preview-panel-report"
                aria-labelledby="output-preview-tab-report"
                className="space-y-4"
                role="tabpanel"
              >
                {audioObjectUrl ? (
                  <div
                    className="rounded-lg border border-border bg-surface p-4 space-y-3"
                    data-testid="output-preview-audio-player"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-sm font-medium text-text">
                        {t("watchlists:outputs.audioPlayerLabel", "Audio playback")}
                      </div>
                      {scriptDownloadUrl && (
                        <Button
                          size="small"
                          icon={<ScrollText className="h-3.5 w-3.5" aria-hidden />}
                          onClick={() => void handleReviewScript()}
                          data-testid="output-preview-review-script"
                        >
                          {t("watchlists:overview.latest.actions.reviewScript", "Review script")}
                        </Button>
                      )}
                    </div>
                    <audio
                      ref={audioRef}
                      preload="metadata"
                      className="w-full"
                      src={audioObjectUrl}
                      onLoadedMetadata={(event) => {
                        event.currentTarget.playbackRate = playbackRate
                        setDuration(
                          Number.isFinite(event.currentTarget.duration)
                            ? event.currentTarget.duration
                            : 0
                        )
                        setElapsed(event.currentTarget.currentTime || 0)
                      }}
                      onTimeUpdate={(event) => setElapsed(event.currentTarget.currentTime || 0)}
                      onPlay={() => {
                        setPlaying(true)
                        setHasPlayed(true)
                      }}
                      onPause={() => setPlaying(false)}
                      onEnded={() => setPlaying(false)}
                      onError={() => {
                        setPlaying(false)
                        setAudioPlaybackError(true)
                      }}
                    >
                      {t(
                        "watchlists:outputs.audioPlayerUnsupported",
                        "Your browser does not support audio playback."
                      )}
                    </audio>
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                      <div className="flex items-center gap-1.5">
                        <Button
                          size="small"
                          className="min-h-11 min-w-11"
                          icon={<RotateCcw className="h-3.5 w-3.5" aria-hidden />}
                          aria-label={t("watchlists:outputs.audioSkipBack", "Back 15 seconds")}
                          data-testid="output-preview-audio-skip-back"
                          onClick={() => handleSkipAudio(-15)}
                        >
                          -15s
                        </Button>
                        <Button
                          type="primary"
                          className="min-h-11"
                          icon={playing ? <Pause className="h-4 w-4" aria-hidden /> : <Play className="h-4 w-4" aria-hidden />}
                          aria-label={t("watchlists:overview.latest.playback.playAria", "{{action}} {{name}}", {
                            action: playbackLabel,
                            name: displayTitle
                          })}
                          onClick={() => void handleTogglePlayback()}
                        >
                          {playbackLabel}
                        </Button>
                        <Button
                          size="small"
                          className="min-h-11 min-w-11"
                          icon={<RotateCw className="h-3.5 w-3.5" aria-hidden />}
                          aria-label={t("watchlists:outputs.audioSkipForward", "Forward 15 seconds")}
                          data-testid="output-preview-audio-skip-forward"
                          onClick={() => handleSkipAudio(15)}
                        >
                          +15s
                        </Button>
                      </div>
                      <label className="min-w-0 flex-1 text-xs text-text-muted">
                        <span className="sr-only">
                          {t("watchlists:overview.latest.playback.seekAria", "Seek {{name}}", {
                            name: displayTitle
                          })}
                        </span>
                        <input
                          type="range"
                          min={0}
                          max={duration || 0}
                          step={1}
                          value={Math.min(elapsed, duration || 0)}
                          aria-label={t("watchlists:overview.latest.playback.seekAria", "Seek {{name}}", {
                            name: displayTitle
                          })}
                          onChange={(event) => {
                            const next = Number(event.target.value)
                            if (audioRef.current) audioRef.current.currentTime = next
                            setElapsed(next)
                          }}
                          className="min-h-11 w-full accent-primary"
                        />
                      </label>
                      <span className="shrink-0 text-xs tabular-nums text-text-muted">
                        {formatClock(elapsed)} / {formatClock(duration)}
                      </span>
                    </div>
                    <div
                      className="flex flex-wrap items-center gap-1.5"
                      role="group"
                      aria-label={t("watchlists:outputs.audioSpeedAria", "Playback speed")}
                    >
                      <span className="text-xs text-text-muted">
                        {t("watchlists:outputs.audioSpeedLabel", "Speed")}:
                      </span>
                      {[1, 1.25, 1.5, 2].map((rate) => (
                        <Button
                          key={rate}
                          size="small"
                          type={playbackRate === rate ? "primary" : "default"}
                          aria-pressed={playbackRate === rate}
                          data-testid={`output-preview-audio-speed-${rate}`}
                          onClick={() => setPlaybackRate(rate)}
                        >
                          {`${rate}×`}
                        </Button>
                      ))}
                    </div>
                    {audioPlaybackError && (
                      <p className="text-sm text-danger" role="alert">
                        {t(
                          "watchlists:overview.latest.playback.error",
                          "Audio could not be played. Open the report or regenerate audio."
                        )}
                      </p>
                    )}
                  </div>
                ) : (
                  <Empty
                    description={t("watchlists:outputs.noContent", "No content available")}
                    image={Empty.PRESENTED_IMAGE_SIMPLE}
                  />
                )}
                {showAudioProviderNotice && <AudioProviderNotice />}
              </div>
            )}

            {activeTab === "evidence" && output && hasReportEvidenceMetadata && (
              <div
                id="output-preview-panel-evidence"
                aria-labelledby="output-preview-tab-evidence"
                className="rounded-lg border border-border bg-surface p-3"
                role="tabpanel"
              >
                <ReportEvidencePanel
                  outputId={output.id}
                  compact
                  onOpenInUpdates={onClose}
                />
              </div>
            )}

            {activeTab === "delivery" && (
              <div
                id="output-preview-panel-delivery"
                aria-labelledby="output-preview-tab-delivery"
                className="space-y-4"
                role="tabpanel"
              >
                {renderMetadataCard()}
              </div>
            )}
          </div>
        ) : content ? (
          <div className="space-y-4">
            {renderCompactProvenanceStrip()}
            {renderDrawerTabs()}

            {activeTab === "report" && (
              <div
                id="output-preview-panel-report"
                aria-labelledby="output-preview-tab-report"
                className="space-y-3"
                role="tabpanel"
              >
                {/* View mode toggle for HTML and Markdown */}
                {supportsRenderedToggle && (
                  <div className="flex justify-end">
                    <Segmented
                      size="small"
                      data-testid="output-preview-view-mode"
                      options={[
                        { value: "rendered", label: t("watchlists:outputs.rendered", "Rendered") },
                        { value: "source", label: t("watchlists:outputs.source", "Source") }
                      ]}
                      value={viewMode}
                      onChange={(v) => setViewMode(v as "rendered" | "source")}
                    />
                  </div>
                )}

                {/* Content display — narrative FIRST */}
                {isHtmlFormat && viewMode === "rendered" ? (
                  <div
                    className="p-4 bg-surface rounded-lg border border-border overflow-auto max-h-[calc(100dvh-220px)]"
                    tabIndex={0}
                    data-testid="output-preview-html-rendered"
                  >
                    <div
                      className="prose dark:prose-invert max-w-[68ch]"
                      dangerouslySetInnerHTML={{ __html: sanitizedHtml || "" }}
                    />
                  </div>
                ) : isMarkdownFormat && viewMode === "rendered" ? (
                  <div
                    className="p-4 bg-surface rounded-lg border border-border overflow-auto max-h-[calc(100dvh-220px)]"
                    tabIndex={0}
                    data-testid="output-preview-markdown-rendered"
                  >
                    <div
                      className="prose dark:prose-invert max-w-[68ch] break-words prose-p:leading-relaxed"
                      dangerouslySetInnerHTML={{ __html: sanitizedMarkdownHtml || "" }}
                    />
                  </div>
                ) : (
                  <pre
                    className="p-4 bg-bg text-text rounded-lg font-mono text-xs overflow-auto max-h-[calc(100dvh-220px)] whitespace-pre-wrap border border-border"
                    tabIndex={0}
                    data-testid="output-preview-source"
                  >
                    {content}
                  </pre>
                )}
              </div>
            )}

            {activeTab === "evidence" && output && hasReportEvidenceMetadata && (
              <div
                id="output-preview-panel-evidence"
                aria-labelledby="output-preview-tab-evidence"
                className="rounded-lg border border-border bg-surface p-3"
                role="tabpanel"
              >
                <ReportEvidencePanel
                  outputId={output.id}
                  compact
                  onOpenInUpdates={onClose}
                />
              </div>
            )}

            {activeTab === "delivery" && (
              <div
                id="output-preview-panel-delivery"
                aria-labelledby="output-preview-tab-delivery"
                className="space-y-4"
                role="tabpanel"
              >
                {renderMetadataCard()}
              </div>
            )}
          </div>
        ) : (
          <div className="space-y-4" role="region" aria-label={displayTitle} tabIndex={0}>
            {renderCompactProvenanceStrip()}
            {renderAudioArtifactGraph()}
            {renderStageRetryControls()}
            {renderDiagnosticsDisclosure()}
            {output && hasReportEvidenceMetadata && (
              <div className="rounded-lg border border-border bg-surface p-3">
                <ReportEvidencePanel
                  outputId={output.id}
                  compact
                  onOpenInUpdates={onClose}
                />
              </div>
            )}
            <Empty
              description={t("watchlists:outputs.noContent", "No content available")}
              image={Empty.PRESENTED_IMAGE_SIMPLE}
            />
          </div>
        )}
      </Drawer>

      <Modal
        rootClassName="watchlists-portal"
        open={Boolean(unknownDeliveryConfirm)}
        title={
          unknownDeliveryConfirm
            ? t(
                "watchlists:overview.latest.delivery.reviewTitle",
                "Review {{adapter}} delivery retry",
                { adapter: unknownDeliveryConfirm.adapter }
              )
            : ""
        }
        onCancel={() => {
          setUnknownDeliveryConfirm(null)
          setUnknownDeliveryAcknowledged(false)
        }}
        footer={
          unknownDeliveryConfirm
            ? [
                <Button
                  key="cancel"
                  onClick={() => {
                    setUnknownDeliveryConfirm(null)
                    setUnknownDeliveryAcknowledged(false)
                  }}
                >
                  {t("common:cancel", "Cancel")}
                </Button>,
                <Button
                  key="retry"
                  type="primary"
                  danger
                  disabled={!unknownDeliveryAcknowledged}
                  loading={retryingStage === unknownDeliveryConfirm.stageName}
                  onClick={() => {
                    const pending = unknownDeliveryConfirm
                    setUnknownDeliveryConfirm(null)
                    setUnknownDeliveryAcknowledged(false)
                    void handleRetryStage(pending.runId, pending.stageName, {
                      confirm_unknown_delivery_retry: true
                    })
                  }}
                >
                  {t("watchlists:overview.latest.delivery.confirmRetry", "Retry delivery")}
                </Button>
              ]
            : null
        }
      >
        {unknownDeliveryConfirm && (
          <div className="space-y-4">
            <p>
              {t(
                "watchlists:overview.latest.delivery.unknownConfirmation",
                "The provider did not confirm {{adapter}} delivery to {{destination}}. Retrying may send a duplicate.",
                {
                  adapter: unknownDeliveryConfirm.adapter,
                  destination: unknownDeliveryConfirm.destinationLabel
                }
              )}
            </p>
            <p className="font-medium text-text">{unknownDeliveryConfirm.destinationLabel}</p>
            <Checkbox
              checked={unknownDeliveryAcknowledged}
              onChange={(event) => setUnknownDeliveryAcknowledged(event.target.checked)}
            >
              {t(
                "watchlists:overview.latest.delivery.reviewAcknowledgement",
                "I reviewed the destination and accept the duplicate-delivery risk."
              )}
            </Checkbox>
          </div>
        )}
      </Modal>

      <Modal
        rootClassName="watchlists-portal"
        open={scriptOpen}
        title={scriptTitle}
        onCancel={() => setScriptOpen(false)}
        footer={null}
      >
        {scriptLoading ? (
          <p>{t("watchlists:overview.latest.scriptLoading", "Loading script")}</p>
        ) : scriptErrorKind ? (
          <p className="text-danger" role="alert">
            {scriptErrorKind === "missing"
              ? t("watchlists:overview.latest.scriptMissing", "This script artifact is no longer available.")
              : t(
                  "watchlists:overview.latest.scriptAccessError",
                  "Script access failed. Check your sign-in and server connection."
                )}
          </p>
        ) : (
          <pre className="max-h-[60dvh] overflow-auto whitespace-pre-wrap break-words text-sm">
            {scriptText}
          </pre>
        )}
      </Modal>
    </>
  )
}
