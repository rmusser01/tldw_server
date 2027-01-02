import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import {
  Button,
  Empty,
  Modal,
  Spin
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import {
  AlertTriangle,
  BellRing,
  CalendarClock,
  CheckCircle2,
  Newspaper
} from "lucide-react"
import type { TFunction } from "i18next"
import { useTranslation } from "react-i18next"
import {
  useAssertCurrentWatchlistsAccount,
  useInvalidateWatchlists,
  useSetWatchlistsQueryData,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import { useWatchlistsStore } from "@/store/watchlists"
import {
  checkWatchlistSourcesNow,
  createWatchlistJob,
  createWatchlistSource,
  fetchJobRuns,
  fetchWatchlistRuns,
  getWatchlistJob,
  getWatchlistTemplate,
  getWatchlistRunBriefing,
  previewWatchlistSchedule,
  previewWatchlistTemplate,
  retryWatchlistBriefingStage,
  triggerWatchlistRun,
  updateWatchlistJob,
  updateWatchlistSource
} from "@/services/watchlists"
import {
  fetchWatchlistsOverviewData,
  getOverviewTabBadges,
  type WatchlistsOverviewData
} from "@/services/watchlists-overview"
import { describeNextRun, isOverdue } from "../shared/next-run"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { Alert as DesignSystemAlert } from "@/components/ui"
import { Badge } from "@/components/ui/primitives/Badge"
import { StatusTag } from "../shared/StatusTag"
import {
  toPipelineJobCreatePayload,
  toPipelineTestJobCreatePayload
} from "./pipeline-contract"
import {
  PipelineWizard,
  type PipelineWizardTestOptions
} from "./PipelineWizard"
import {
  buildPipelineWizardSchedule,
  toBriefingPipelineDraft,
  getPipelineWizardBriefingOutcome,
  type PipelineWizardSourceBinding,
  type PipelineWizardDraft,
  waitForPipelineWizardBriefing
} from "./pipeline-wizard-state"
import { getWizardSourceLink, syncPipelineWizardSources, testPipelineWizardSources } from "./pipeline-wizard-sources"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import { normalizeLegacyBriefingContract } from "../shared/briefing-contract"
import { isWatchlistRunActive, isWatchlistRunSuccessful } from "../shared/runStatus"
import { normalizeWatchlistTemplateName } from "../shared/templateNames"
import { trackWatchlistsOnboardingTelemetry } from "@/utils/watchlists-onboarding-telemetry"
import { useScopeSources } from "../JobsTab/useScopeSources"
import type { WatchlistJob, WatchlistSource } from "@/types/watchlists"
import type {
  WatchlistBriefingProjection,
  WatchlistBriefingRetryStage
} from "@/types/watchlists"
import { LatestBriefing, stageLabel } from "./LatestBriefing"
import {
  blockingFailureAnnouncement,
  transitionAnnouncement
} from "../shared/watchlists-announcements"

const OVERVIEW_REFRESH_INTERVAL_MS = 30_000

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value)

interface BriefingActionKey {
  watchlistId: number
  occurrenceId: number
  runId: number
  jobId: number
}

const sameBriefingActionKey = (
  left: BriefingActionKey,
  right: BriefingActionKey
): boolean =>
  left.watchlistId === right.watchlistId &&
  left.occurrenceId === right.occurrenceId &&
  left.runId === right.runId &&
  left.jobId === right.jobId

export const extractPipelineErrorMessage = (error: unknown): string => {
  if (typeof error === "string") return error.trim()
  if (!isRecord(error)) {
    return error instanceof Error && error.message.trim().length > 0
      ? error.message.trim()
      : ""
  }

  const response = isRecord(error.response) ? error.response : undefined
  const data = response && isRecord(response.data) ? response.data : undefined
  const detail = data ? data.detail : error.detail

  if (typeof detail === "string") return detail.trim()
  if (isRecord(detail)) {
    const message = detail.message
    if (typeof message === "string" && message.trim().length > 0) {
      return message.trim()
    }
    const code = detail.code
    if (typeof code === "string" && code.trim().length > 0) {
      return code.trim()
    }
  }

  const message = error.message
  if (typeof message === "string" && message.trim().length > 0) {
    return message.trim()
  }

  return error instanceof Error && error.message.trim().length > 0
    ? error.message.trim()
    : ""
}

interface OverviewStatProps {
  icon: React.ReactNode
  label: string
  value: string
  detail?: string
  onClick: () => void
  testId?: string
}

/** One figure that opens the view behind it. */
const OverviewStat: React.FC<OverviewStatProps> = ({ icon, label, value, detail, onClick, testId }) => (
  <button
    type="button"
    className="flex min-h-16 cursor-pointer flex-col items-start gap-1 rounded-xl border border-border bg-surface p-3 text-start transition-colors hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
    onClick={onClick}
    data-testid={testId}
  >
    <span className="flex items-center gap-2 text-xs font-medium text-text-muted">{icon}{label}</span>
    <span className="text-base font-semibold text-text">{value}</span>
    {detail && <span className="text-xs text-text-muted">{detail}</span>}
  </button>
)

const formatPausedFeedReason = (status: string | null | undefined): string => {
  const raw = String(status || "").trim()
  if (!raw) return "Paused"
  const match = raw.match(/paused[:_\s-]+(.+)$/i)
  if (!match) return "Paused after repeated errors"
  const detail = match[1].replace(/^http[_\s-]*/i, "").replace(/[_-]+/g, " ").trim()
  return detail ? `Paused: ${detail}` : "Paused after repeated errors"
}

const externalDeliveryLabels = (job: WatchlistJob, t: TFunction): string[] => {
  const { delivery } = normalizeLegacyBriefingContract(job.output_prefs, {
    scheduled: Boolean(job.schedule_expr)
  }).contract
  const labels: string[] = []
  if (delivery.email.enabled) {
    labels.push(t("watchlists:overview.pipelineSetup.receipt.destinations.email", "Email: {{recipients}}", {
      recipients: (delivery.email.recipients ?? []).join(", ")
    }))
  }
  if (delivery.chatbook.enabled) {
    labels.push(t("watchlists:overview.pipelineSetup.fields.chatbookDelivery", "Chatbook"))
  }
  return labels
}

export const OverviewTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const [politeAnnouncement, setPoliteAnnouncement] = useState("")
  const [assertiveAnnouncement, setAssertiveAnnouncement] = useState("")
  const [pipelineSetupOpen, setPipelineSetupOpen] = useState(false)
  const [savedBriefing, setSavedBriefing] = useState<{
    jobId: number
    watchlistId: number | null
    manual: boolean
    nextRun?: string | null
  }>()
  const [pipelineSetupSubmitting, setPipelineSetupSubmitting] = useState(false)
  const [pipelinePreviewLoading, setPipelinePreviewLoading] = useState(false)
  const [pipelinePreviewError, setPipelinePreviewError] = useState<string | null>(null)
  const [pipelinePreviewRendered, setPipelinePreviewRendered] = useState<string | null>(null)
  const [pipelinePreviewRunId, setPipelinePreviewRunId] = useState<number | null>(null)
  const [pipelinePreviewWarnings, setPipelinePreviewWarnings] = useState<string[]>([])
  const [pipelineSetupError, setPipelineSetupError] = useState<string | null>(null)
  const [pipelineInitialDraft, setPipelineInitialDraft] = useState<Partial<PipelineWizardDraft>>()
  const [pipelineSessionKey, setPipelineSessionKey] = useState(0)
  const [resumingSourceIds, setResumingSourceIds] = useState<number[]>([])
  const previousBriefingRef = useRef<WatchlistBriefingProjection | null>(null)
  const explicitPoliteAnnouncementRef = useRef(false)
  const [pendingStage, setPendingStage] = useState<WatchlistBriefingRetryStage | null>(null)
  const [modal, modalHolder] = Modal.useModal()
  const [operation, setOperation] = useState<{
    jobId: number
    runId?: number
    stage?: WatchlistBriefingRetryStage
    status?: string
    at: number
    uncertain?: boolean
    regenerate?: boolean
  }>()
  const [startingRun, setStartingRun] = useState(false)
  const [checkingFeeds, setCheckingFeeds] = useState(false)
  const runToken = useRef<symbol | null>(null)
  const checkFeedsTokenRef = useRef<symbol | null>(null)
  const briefingActionGenerationRef = useRef(0)
  const briefingActionControllerRef = useRef<AbortController | null>(null)
  const briefingActionKeyRef = useRef<BriefingActionKey | null>(null)
  const pipelineSetupRestoreFocusTargetRef = useRef<HTMLElement | null>(null)
  const pipelineSetupWasOpenRef = useRef(false)
  const pipelinePersistedJobIdRef = useRef<number | null>(null)
  const pipelineSourceBindingRef = useRef<PipelineWizardSourceBinding | null>(null)

  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setRunsStatusFilter = useWatchlistsStore((s) => s.setRunsStatusFilter)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const openSourceForm = useWatchlistsStore((s) => s.openSourceForm)
  const openOutputPreview = useWatchlistsStore((s) => s.openOutputPreview)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const hasSelectedWatchlist = selectedWatchlistId != null
  const overviewQuery = useWatchlistsQuery("overview", { watchlist_id: selectedWatchlistId },
    ({ signal }) => fetchWatchlistsOverviewData({ watchlist_id: selectedWatchlistId ?? undefined }, signal), {
      enabled: hasSelectedWatchlist,
      refetchInterval: OVERVIEW_REFRESH_INTERVAL_MS,
      refetchIntervalInBackground: false
    })
  const data = overviewQuery.data ?? null
  const loading = overviewQuery.isLoading
  const error = overviewQuery.isError && overviewQuery.error.name !== "AbortError"
    ? t("watchlists:overview.fetchError", "Failed to load Briefing")
    : null
  const { sources: pipelineSources, loading: pipelineSourcesLoading, isError: pipelineSourcesError } =
    useScopeSources(selectedWatchlistId, pipelineSetupOpen && hasSelectedWatchlist)
  const setQueryData = useSetWatchlistsQueryData()
  const assertCurrentAccount = useAssertCurrentWatchlistsAccount()
  const invalidate = useInvalidateWatchlists()

  useEffect(() => {
    briefingActionGenerationRef.current += 1
    briefingActionControllerRef.current?.abort()
    briefingActionControllerRef.current = null
    briefingActionKeyRef.current = null
    setPendingStage(null)
    setOperation(undefined)
    setStartingRun(false)
    checkFeedsTokenRef.current = null
    setCheckingFeeds(false)
    previousBriefingRef.current = null
    explicitPoliteAnnouncementRef.current = false
    setPoliteAnnouncement("")
    setAssertiveAnnouncement("")
    return () => {
      runToken.current = null
      checkFeedsTokenRef.current = null
      briefingActionControllerRef.current?.abort()
    }
  }, [selectedWatchlistId])

  const announceBriefingTransition = useCallback((next: WatchlistBriefingProjection | null) => {
    const previous = previousBriefingRef.current
    if (!next) {
      if (!explicitPoliteAnnouncementRef.current) {
        previousBriefingRef.current = null
        setPoliteAnnouncement("")
      }
      setAssertiveAnnouncement("")
      return
    }
    const pendingAction = briefingActionKeyRef.current
    if (pendingAction && selectedWatchlistId != null && !sameBriefingActionKey(pendingAction, {
      watchlistId: selectedWatchlistId,
      occurrenceId: next.occurrence_id,
      runId: next.run_id,
      jobId: next.job_id
    })) {
      briefingActionGenerationRef.current += 1
      briefingActionControllerRef.current?.abort()
      briefingActionControllerRef.current = null
      briefingActionKeyRef.current = null
      setPendingStage(null)
    }
    const polite = transitionAnnouncement(previous, next, t)
    const assertive = blockingFailureAnnouncement(previous, next, t)
    if (polite || assertive) {
      explicitPoliteAnnouncementRef.current = false
      setPoliteAnnouncement(polite || "")
    } else if (!explicitPoliteAnnouncementRef.current) {
      setPoliteAnnouncement("")
    }
    setAssertiveAnnouncement(assertive || "")
    previousBriefingRef.current = next
  }, [selectedWatchlistId, t])

  const applyBriefingProjection = useCallback((next: WatchlistBriefingProjection) => {
    setQueryData<WatchlistsOverviewData>("overview", { watchlist_id: selectedWatchlistId }, (current) => current ? {
      ...current,
      fetchedAt: new Date().toISOString(),
      latestBriefing: next
    } : current)
  }, [selectedWatchlistId, setQueryData])

  useEffect(() => {
    announceBriefingTransition(data?.latestBriefing ?? null)
  }, [announceBriefingTransition, data?.latestBriefing])

  useEffect(() => {
    if (!data?.outputs.total) return
    void trackWatchlistsOnboardingTelemetry({
      type: "quick_setup_first_run_succeeded",
      source: "overview"
    })
    void trackWatchlistsOnboardingTelemetry({
      type: "quick_setup_first_output_succeeded",
      source: "overview"
    })
  }, [data?.outputs.total])

  useLayoutEffect(() => {
    if (pipelineSetupOpen) {
      if (!pipelineSetupWasOpenRef.current) {
        pipelineSetupRestoreFocusTargetRef.current =
          pipelineSetupRestoreFocusTargetRef.current || getFocusableActiveElement()
      }
      pipelineSetupWasOpenRef.current = true
      return
    }

    if (pipelineSetupWasOpenRef.current) {
      pipelineSetupWasOpenRef.current = false
      restoreFocusToElement(pipelineSetupRestoreFocusTargetRef.current)
      pipelineSetupRestoreFocusTargetRef.current = null
    }
  }, [pipelineSetupOpen])

  const handleOpenRun = useCallback((runId: number) => {
    setActiveTab("runs")
    openRunDetail(runId)
  }, [openRunDetail, setActiveTab])

  const handleOpenItems = useCallback(() => {
    setActiveTab("items")
  }, [setActiveTab])

  const handleOpenJobs = useCallback(() => {
    setActiveTab("jobs")
  }, [setActiveTab])

  const handleOpenSources = useCallback(() => {
    setActiveTab("sources")
  }, [setActiveTab])

  const handleOpenBriefingReport = useCallback((outputId: number) => {
    setActiveTab("outputs")
    openOutputPreview(outputId)
  }, [openOutputPreview, setActiveTab])

  const handleReviewDeliverySettings = useCallback((jobId: number) => {
    setActiveTab("jobs")
    openJobForm(jobId)
  }, [openJobForm, setActiveTab])

  const runBriefingRecovery = useCallback(async (
    runId: number,
    stage: WatchlistBriefingRetryStage,
    options: {
      regenerate?: boolean
      confirm_unknown_delivery_retry?: boolean
    },
    errorKey: string,
    errorFallback: string
  ) => {
    const target = previousBriefingRef.current
    if (selectedWatchlistId == null || !target || target.run_id !== runId) return

    if (briefingActionControllerRef.current || runToken.current || checkFeedsTokenRef.current) return
    setPendingStage(stage)
    const controller = new AbortController()
    const generation = ++briefingActionGenerationRef.current
    const actionKey: BriefingActionKey = {
      watchlistId: selectedWatchlistId,
      occurrenceId: target.occurrence_id,
      runId: target.run_id,
      jobId: target.job_id
    }
    briefingActionControllerRef.current = controller
    briefingActionKeyRef.current = actionKey

    const receipt = { jobId: target.job_id, runId, stage, regenerate: options.regenerate }
    try {
      if (operation?.runId === runId && operation.stage === stage) {
        // An earlier response or poll can still describe the failed attempt.
        const fresh = await getWatchlistRunBriefing(runId, controller.signal)
        if (controller.signal.aborted || generation !== briefingActionGenerationRef.current ||
            fresh.run_id !== runId || fresh.occurrence_id !== target.occurrence_id || fresh.job_id !== target.job_id) return
        applyBriefingProjection(fresh)
        const currentStage = fresh.stages[stage]
        if (!currentStage || currentStage.status === "queued" || currentStage.status === "running" ||
            (currentStage.status === "ready" && !options.regenerate)) return
        const confirmed = await modal.confirm({
          rootClassName: "watchlists-portal",
          title: t("watchlists:overview.operation.repeatStage", "Request this step again?"),
          content: t("watchlists:overview.operation.checkStage", "Check Activity for run #{{id}} before repeating this step.", { id: runId }),
          okText: t("watchlists:overview.operation.retryAgain", "Request again"),
          cancelText: t("common:cancel", "Cancel")
        })
        if (!confirmed || controller.signal.aborted || generation !== briefingActionGenerationRef.current) return
      }
      const next = await retryWatchlistBriefingStage(runId, stage, {
        ...options,
        signal: controller.signal
      })
      const current = previousBriefingRef.current
      if (
        controller.signal.aborted ||
        generation !== briefingActionGenerationRef.current ||
        !current ||
        !sameBriefingActionKey(actionKey, {
          watchlistId: selectedWatchlistId,
          occurrenceId: current.occurrence_id,
          runId: current.run_id,
          jobId: current.job_id
        }) ||
        next.occurrence_id !== actionKey.occurrenceId ||
        next.run_id !== actionKey.runId ||
        next.job_id !== actionKey.jobId
      ) return
      setOperation({ ...receipt, at: Date.now() })
      applyBriefingProjection(next)
      void invalidate("overview", "runs", "run-detail", "run-audio", "outputs")
    } catch (err) {
      if (controller.signal.aborted || generation !== briefingActionGenerationRef.current) return
      setOperation({ ...receipt, at: Date.now(), uncertain: true })
      console.error("Failed to recover watchlists briefing stage:", err)
      message.error(t(errorKey, errorFallback))
    } finally {
      if (generation === briefingActionGenerationRef.current) {
        briefingActionControllerRef.current = null
        briefingActionKeyRef.current = null
        setPendingStage(null)
      }
    }
  }, [applyBriefingProjection, invalidate, modal, operation, selectedWatchlistId, t])

  const handleRetryBriefingStage = useCallback(async (
    runId: number,
    stage: WatchlistBriefingRetryStage,
    options?: { confirm_unknown_delivery_retry?: boolean }
  ) => {
    await runBriefingRecovery(
      runId,
      stage,
      options || {},
      "watchlists:overview.latest.retryError",
      "Could not retry this briefing stage. Inspect the run for details."
    )
  }, [runBriefingRecovery])

  const handleRegenerateBriefing = useCallback(async (
    runId: number,
    stage: WatchlistBriefingRetryStage
  ) => {
    await runBriefingRecovery(
      runId,
      stage,
      { regenerate: true },
      "watchlists:overview.latest.regenerateError",
      "Could not regenerate audio. Inspect the run for details."
    )
  }, [runBriefingRecovery])

  const handleOpenAlerts = useCallback(() => {
    setActiveTab("alerts")
  }, [setActiveTab])

  const handleOpenFailedRuns = useCallback(() => {
    if (
      typeof setRunsStatusFilter === "function" &&
      ((data?.runs.failed ?? 0) > 0 || (data?.runs.partial ?? 0) > 0 || (data?.health?.tabBadges?.runs ?? 0) > 0)
    ) {
      setRunsStatusFilter("failed,partial")
    }
    setActiveTab("runs")
  }, [data?.health?.tabBadges?.runs, data?.runs.failed, data?.runs.partial, setActiveTab, setRunsStatusFilter])

  const handleResumePausedSource = useCallback(async (source: WatchlistSource) => {
    setResumingSourceIds((prev) => (prev.includes(source.id) ? prev : [...prev, source.id]))
    try {
      await updateWatchlistSource(source.id, { active: true })
      void invalidate("overview", "sources")
      message.success(t("watchlists:sources.updated", "Feed resumed"))
    } catch (err) {
      console.error("Failed to resume paused watchlist feed:", err)
      message.error(t("watchlists:sources.toggleError", "Could not resume feed"))
    } finally {
      setResumingSourceIds((prev) => prev.filter((id) => id !== source.id))
    }
  }, [invalidate, t])

  const handleEditPausedSource = useCallback((sourceId: number) => {
    setActiveTab("sources")
    openSourceForm(sourceId)
  }, [openSourceForm, setActiveTab])

  const handleOpenAttentionOutputs = useCallback(() => {
    setActiveTab("outputs")
  }, [setActiveTab])

  useEffect(() => {
    if (!pipelineSetupOpen || !pipelineSourcesError) return
    message.error(t(
      "watchlists:overview.pipelineSetup.sourcesError",
      "Failed to load feeds for the pipeline builder."
    ))
  }, [pipelineSetupOpen, pipelineSourcesError, t])

  const hasSources = (data?.sources.total ?? 0) > 0
  const openPipelineSetup = useCallback(() => {
    pipelineSetupRestoreFocusTargetRef.current = getFocusableActiveElement()
    setPipelinePreviewError(null)
    setPipelinePreviewRendered(null)
    setPipelinePreviewRunId(null)
    setPipelinePreviewWarnings([])
    setPipelineSetupError(null)
    setPipelineInitialDraft(hasSources ? undefined : { sourceMode: "new" })
    pipelinePersistedJobIdRef.current = null
    pipelineSourceBindingRef.current = null
    setPipelineSessionKey((value) => value + 1)
    setPipelineSetupOpen(true)
    void trackWatchlistsOnboardingTelemetry({ type: "pipeline_setup_opened" })
  }, [hasSources])

  useEffect(() => {
    if (typeof window === "undefined") return
    const win = window as { __tldwWatchlistsOpenBriefingSetup?: boolean }
    if (win.__tldwWatchlistsOpenBriefingSetup) {
      delete win.__tldwWatchlistsOpenBriefingSetup
      openPipelineSetup()
    }
    const handleOpenEvent = () => {
      delete win.__tldwWatchlistsOpenBriefingSetup
      openPipelineSetup()
    }
    window.addEventListener("tldw-watchlists-open-briefing-setup", handleOpenEvent)
    return () => {
      window.removeEventListener("tldw-watchlists-open-briefing-setup", handleOpenEvent)
    }
  }, [openPipelineSetup])

  const handleCheckFeedsOnly = useCallback(async () => {
    if (
      selectedWatchlistId == null ||
      checkingFeeds ||
      checkFeedsTokenRef.current ||
      startingRun ||
      pendingStage ||
      runToken.current ||
      briefingActionControllerRef.current
    ) return
    const token = Symbol()
    checkFeedsTokenRef.current = token
    setCheckingFeeds(true)
    try {
      assertCurrentAccount()
      const result = await checkWatchlistSourcesNow([], {
        watchlist_id: selectedWatchlistId,
        all_watchlist_sources: true
      })
      assertCurrentAccount()
      if (checkFeedsTokenRef.current !== token) return
      void invalidate("overview", "items", "items-counts", "sources")
      const checkedCount = typeof result.total === "number"
        ? result.total
        : Array.isArray(result.items)
          ? result.items.length
          : 0
      const ingestedCount = typeof result.ingested === "number" ? result.ingested : 0
      const failedCount = typeof result.failed === "number" ? result.failed : 0
      if (checkedCount === 0) {
        message.info(
          t("watchlists:overview.latest.checkFeeds.noActiveFeeds", "No active feeds to check")
        )
      } else if (failedCount > 0) {
        message.warning(
          ingestedCount > 0
            ? t(
                "watchlists:items.checkFeeds.partialWithNew",
                "Checked {{count}} feeds · {{ingested}} new updates · {{failed}} failed",
                { count: checkedCount, ingested: ingestedCount, failed: failedCount }
              )
            : t(
                "watchlists:items.checkFeeds.partial",
                "Checked {{count}} feeds · {{failed}} failed",
                { count: checkedCount, failed: failedCount }
              )
        )
      } else if (ingestedCount > 0) {
        message.success(
          t(
            "watchlists:items.checkFeeds.successWithNew",
            "Checked {{count}} feeds · {{ingested}} new updates",
            { count: checkedCount, ingested: ingestedCount }
          )
        )
      } else {
        message.success(
          t(
            "watchlists:items.checkFeeds.successUpToDate",
            "Checked {{count}} feeds · All up to date",
            { count: checkedCount }
          )
        )
      }
    } catch (err) {
      if ((err as { name?: string } | null)?.name === "AbortError") return
      if (checkFeedsTokenRef.current !== token) return
      console.error("Failed to check watchlist feeds:", err)
      message.error(
        t("watchlists:items.checkFeeds.error", "Could not check feeds. Try again later.")
      )
    } finally {
      if (checkFeedsTokenRef.current === token) {
        checkFeedsTokenRef.current = null
        setCheckingFeeds(false)
      }
    }
  }, [assertCurrentAccount, checkingFeeds, invalidate, message, pendingStage, selectedWatchlistId, startingRun, t])

  // The hook, unlike Modal.confirm, follows the theme.
  const handleTestLatest = useCallback(async (jobId?: number) => {
    if (!jobId) {
      openPipelineSetup()
      return
    }
    if (runToken.current || briefingActionControllerRef.current || checkingFeeds || checkFeedsTokenRef.current) return
    const token = Symbol()
    runToken.current = token
    setStartingRun(true)
    const finish = () => {
      if (runToken.current !== token) return
      runToken.current = null
      setStartingRun(false)
    }
    const run = async () => {
      if (runToken.current !== token) return
      try {
        assertCurrentAccount()
        const result = await triggerWatchlistRun(jobId)
        if (runToken.current !== token) return
        setOperation({ jobId, runId: result.id, status: result.status, at: Date.now() })
        message.success(t("watchlists:jobs.runTriggered", "Run triggered"))
        explicitPoliteAnnouncementRef.current = true
        setPoliteAnnouncement(t(
          "watchlists:overview.latest.announcements.testQueued",
          "Run queued. Progress will appear in the latest briefing."
        ))
        void invalidate("overview", "runs")
      } catch (err) {
        if ((err as { name?: string } | null)?.name === "AbortError") return
        if (runToken.current !== token) return
        setOperation({ jobId, at: Date.now(), uncertain: true })
        console.error("Failed to start watchlists briefing run:", err)
        void invalidate("overview", "runs")
      } finally {
        finish()
      }
    }
    const repeat = operation?.jobId === jobId && !operation.stage
    let destinations: string[]
    try {
      if (repeat && (operation.uncertain || isWatchlistRunActive(operation.status))) {
        // An active run is evidence to wait, not proof of which click started it.
        const recent = await fetchJobRuns(jobId, { page: 1, size: 20 })
        if (runToken.current !== token) return
        const active = recent.items.find(item => item.job_id === jobId && isWatchlistRunActive(item.status))
        if (active) {
          setOperation({ jobId, runId: active.id, status: active.status, at: Date.now() })
          finish()
          return
        }
      }
      destinations = externalDeliveryLabels(await getWatchlistJob(jobId), t)
      if (runToken.current !== token) return
      assertCurrentAccount()
    } catch (err) {
      finish()
      console.error("Failed to check watchlists delivery settings before running:", err)
      message.error(t("watchlists:overview.latest.testError", "Could not start the run."))
      return
    }
    if (destinations.length === 0 && !repeat) {
      await run()
      return
    }
    // A run is live: it sends to every configured destination.
    modal.confirm({
      rootClassName: "watchlists-portal",
      title: repeat
        ? t("watchlists:overview.operation.repeatRun", "Start another run?")
        : t("watchlists:overview.runNow.confirmTitle", "Run and deliver this briefing?"),
      content: (
        <>
          {repeat && <p>{t("watchlists:overview.operation.repeatWarning", "A previous request may already have run. Another run can produce duplicate reports or deliveries.")}</p>}
          {destinations.length > 0 && <p>{t("watchlists:overview.runNow.confirmBody", "This run will also be sent to:")}</p>}
          <ul className="list-disc ps-5">
            {destinations.map((destination) => <li key={destination}>{destination}</li>)}
          </ul>
        </>
      ),
      okText: destinations.length
        ? t("watchlists:overview.runNow.confirm", "Run and deliver")
        : t("watchlists:overview.operation.runAgain", "Run again"),
      cancelText: t("common:cancel", "Cancel"),
      onCancel: finish,
      onOk: run
    })
  }, [assertCurrentAccount, checkingFeeds, invalidate, modal, openPipelineSetup, operation, t])

  const closePipelineSetup = useCallback(() => {
    if (pipelineSetupSubmitting) return
    setPipelineSetupOpen(false)
    setPipelinePreviewLoading(false)
    setPipelinePreviewError(null)
    setPipelinePreviewRendered(null)
    setPipelinePreviewRunId(null)
    setPipelinePreviewWarnings([])
    setPipelineSetupError(null)
    setPipelineInitialDraft(undefined)
  }, [pipelineSetupSubmitting])

  const generatePipelineTemplatePreview = useCallback(async (wizardDraft: PipelineWizardDraft) => {
    setPipelinePreviewLoading(true)
    setPipelinePreviewError(null)
    setPipelinePreviewRendered(null)
    setPipelinePreviewRunId(null)
    setPipelinePreviewWarnings([])

    try {
      const draft = toBriefingPipelineDraft(wizardDraft)
      const templateName = normalizeWatchlistTemplateName(draft.templateName)
      if (!templateName) {
        setPipelinePreviewError(
          t(
            "watchlists:overview.pipelineSetup.preview.templateRequired",
            "Select a template before generating preview."
          )
        )
        void trackWatchlistsOnboardingTelemetry({
          type: "pipeline_setup_preview_generated",
          status: "error"
        })
        return
      }

      const runResult = await fetchWatchlistRuns({
        watchlist_id: selectedWatchlistId ?? undefined,
        page: 1,
        size: 50
      })
      const completedRun = (Array.isArray(runResult.items) ? runResult.items : []).find(
        (run) => isWatchlistRunSuccessful(run.status)
      )
      if (!completedRun) {
        setPipelinePreviewError(
          t(
            "watchlists:overview.pipelineSetup.preview.noRunContext",
            "Run any monitor once, then generate template preview."
          )
        )
        void trackWatchlistsOnboardingTelemetry({
          type: "pipeline_setup_preview_generated",
          status: "no_run_context"
        })
        return
      }

      const template = await getWatchlistTemplate(templateName)
      const templateContent = String(template.content || "")
      const templateFormat = template.format === "html" ? "html" : "md"
      if (!templateContent.trim()) {
        setPipelinePreviewError(
          t(
            "watchlists:overview.pipelineSetup.preview.templateEmpty",
            "Template has no content. Save template content before previewing."
          )
        )
        void trackWatchlistsOnboardingTelemetry({
          type: "pipeline_setup_preview_generated",
          status: "template_empty",
          run_id: completedRun.id
        })
        return
      }

      const previewResult = await previewWatchlistTemplate(
        templateContent,
        completedRun.id,
        templateFormat
      )
      const rendered = String(previewResult.rendered || "")
      const warningCount = Array.isArray(previewResult.warnings)
        ? previewResult.warnings.filter(
            (warning) => typeof warning === "string" && warning.trim().length > 0
          ).length
        : 0
      setPipelinePreviewRunId(completedRun.id)
      setPipelinePreviewRendered(rendered)
      setPipelinePreviewWarnings(
        Array.isArray(previewResult.warnings)
          ? previewResult.warnings
            .filter((warning) => typeof warning === "string" && warning.trim().length > 0)
            .map((warning) => warning.trim())
          : []
      )
      if (!rendered.trim()) {
        setPipelinePreviewError(
          t(
            "watchlists:overview.pipelineSetup.preview.emptyResult",
            "Template preview returned no output for this run context."
          )
        )
        void trackWatchlistsOnboardingTelemetry({
          type: "pipeline_setup_preview_generated",
          status: "empty",
          run_id: completedRun.id,
          warning_count: warningCount
        })
      } else {
        void trackWatchlistsOnboardingTelemetry({
          type: "pipeline_setup_preview_generated",
          status: "success",
          run_id: completedRun.id,
          warning_count: warningCount
        })
      }
    } catch (err) {
      console.error("Failed to generate pipeline template preview:", err)
      setPipelinePreviewError(
        t(
          "watchlists:overview.pipelineSetup.preview.error",
          "Template preview failed. Verify template and run context, then retry."
        )
      )
      void trackWatchlistsOnboardingTelemetry({
        type: "pipeline_setup_preview_generated",
        status: "error"
      })
    } finally {
      setPipelinePreviewLoading(false)
    }
  }, [selectedWatchlistId, t])

  const persistInactivePipeline = useCallback(async (
    wizardDraft: PipelineWizardDraft,
    requestedJobId?: number,
    testOptions?: PipelineWizardTestOptions
  ) => {
    assertCurrentAccount(testOptions?.signal)
    const binding = await syncPipelineWizardSources({
      draft: wizardDraft,
      watchlistId: selectedWatchlistId,
      sessionKey: pipelineSessionKey,
      binding: pipelineSourceBindingRef.current,
      create: async (payloads, recordCreated) => {
        const ids: number[] = []
        for (const [index, payload] of payloads.entries()) {
          const created = await createWatchlistSource(payload)
          const link = getWizardSourceLink(created)
          recordCreated(index, created.id, selectedWatchlistId == null && link === "attached" ? "existing" : link)
          ids.push(created.id)
        }
        return ids
      },
      update: updateWatchlistSource,
      savePartial: (partial) => { pipelineSourceBindingRef.current = partial }
    })
    if (binding.ids.length > 0) void invalidate("overview", "sources")
    pipelineSourceBindingRef.current = binding
    const sourceIds = binding.ids

    assertCurrentAccount(testOptions?.signal)
    const baseDraft = toBriefingPipelineDraft(wizardDraft, sourceIds)
    const sourceIdSet = new Set(sourceIds)
    const hasOnlyWizardSources = !pipelineSources.some((source) => !sourceIdSet.has(source.id))
    const draft =
      selectedWatchlistId != null
        ? wizardDraft.sourceMode === "existing"
          ? { ...baseDraft, availableSourceIds: pipelineSources.map((s) => s.id) }
          : hasOnlyWizardSources
            ? { ...baseDraft, allWatchlistSources: true }
            : baseDraft
        : baseDraft
    const jobPayload = testOptions
      ? toPipelineTestJobCreatePayload(draft, testOptions)
      : toPipelineJobCreatePayload({ ...draft, active: false })
    const payload = {
      ...jobPayload,
      active: false,
      watchlist_id: selectedWatchlistId ?? undefined
    }
    const jobId = requestedJobId || pipelinePersistedJobIdRef.current
    if (jobId) {
      await updateWatchlistJob(jobId, { ...payload, schedule_expr: payload.schedule_expr ?? null })
      void invalidate("overview", "jobs")
      pipelinePersistedJobIdRef.current = jobId
      return { jobId, draft }
    }

    const job = await createWatchlistJob(payload)
    void invalidate("overview", "jobs")
    pipelinePersistedJobIdRef.current = job.id
    return { jobId: job.id, draft }
  }, [assertCurrentAccount, invalidate, pipelineSessionKey, pipelineSources, selectedWatchlistId])

  const testPipeline = useCallback(async (
    wizardDraft: PipelineWizardDraft,
    options: PipelineWizardTestOptions,
    onProgress: Parameters<typeof waitForPipelineWizardBriefing>[2]
  ) => {
    setPipelineSetupSubmitting(true)
    try {
      const persisted = await persistInactivePipeline(wizardDraft, options.jobId, options)
      assertCurrentAccount(options.signal)
      const run = await triggerWatchlistRun(persisted.jobId)
      void invalidate("overview", "runs")
      const briefing = await waitForPipelineWizardBriefing(
        run.id,
        getWatchlistRunBriefing,
        onProgress,
        { waitForDelivery: options.externalDelivery, signal: options.signal }
      )
      const outcome = getPipelineWizardBriefingOutcome(briefing, options.externalDelivery)
      void invalidate("overview", "runs", "items", "items-counts", "outputs")
      return {
        jobId: persisted.jobId,
        runId: run.id,
        status: outcome.status,
        briefing
      }
    } finally {
      setPipelineSetupSubmitting(false)
    }
  }, [assertCurrentAccount, invalidate, persistInactivePipeline])

  const previewPipelineSchedule = useCallback(async (
    wizardDraft: PipelineWizardDraft,
    options: { signal: AbortSignal }
  ) => {
    const schedule = buildPipelineWizardSchedule(wizardDraft)
    if (!schedule.schedule_expr) return {}
    const preview = await previewWatchlistSchedule({
      schedule_expr: schedule.schedule_expr,
      timezone: schedule.timezone || "UTC"
    }, options.signal)
    return {
      ...(preview.next_run_at ? { nextRunAt: preview.next_run_at } : {}),
      ...(preview.following_run_at ? { followingRunAt: preview.following_run_at } : {})
    }
  }, [])

  const activatePipeline = useCallback(async (
    wizardDraft: PipelineWizardDraft,
    options: { jobId?: number }
  ) => {
    setPipelineSetupSubmitting(true)
    try {
      const persisted = await persistInactivePipeline(wizardDraft, options.jobId)
      assertCurrentAccount()
      const activeJob = await updateWatchlistJob(persisted.jobId, { active: true })
      assertCurrentAccount()
      setSavedBriefing({
        jobId: persisted.jobId,
        watchlistId: selectedWatchlistId,
        manual: wizardDraft.scheduleMode === "manual",
        nextRun: activeJob?.next_run_at
      })
      closePipelineSetup()
      void invalidate("overview", "sources", "jobs")
      setActiveTab("overview")
      return { jobId: persisted.jobId, status: "active" as const }
    } finally {
      setPipelineSetupSubmitting(false)
    }
  }, [assertCurrentAccount, closePipelineSetup, invalidate, persistInactivePipeline, selectedWatchlistId, setActiveTab])

  const testPipelineSource = useCallback(
    (wizardDraft: PipelineWizardDraft) => testPipelineWizardSources(wizardDraft, pipelineSources),
    [pipelineSources]
  )

  const overviewBadges = getOverviewTabBadges(data?.health)
  const pausedSources = Array.isArray(data?.pausedSources) ? data.pausedSources : []
  const problemRuns = data?.runs.recentProblemRuns?.length
    ? data.runs.recentProblemRuns
    : data?.runs.recentFailed ?? []
  const isNewWatchlist = Boolean(data) &&
    data!.sources.total + data!.jobs.total + data!.outputs.total + data!.items.unread === 0
  const overdueRun = data?.jobs.nextRunAt && isOverdue(data.jobs.nextRunAt) ? data.jobs.nextRunAt : null
  const needsAttention = Boolean(
    data &&
    (data.health.attention.total > 0 || overdueRun || pausedSources.length > 0 || problemRuns.length > 0)
  )
  const handleAddFirstFeed = () => {
    setActiveTab("sources")
    openSourceForm()
  }
  const handleImportFeeds = () => {
    if (typeof window !== "undefined") {
      ;(window as { __tldwWatchlistsOpenOpmlImport?: boolean }).__tldwWatchlistsOpenOpmlImport = true
      window.dispatchEvent(new Event("tldw-watchlists-open-opml-import"))
    }
    setActiveTab("sources")
  }

  if (!hasSelectedWatchlist) {
    return (
      <div
        className="rounded-md border border-dashed border-border bg-surface p-6"
        data-testid="watchlists-overview-no-watchlist"
      >
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description={(
            <span>
              {t("watchlists:overview.noWatchlist.title", "Create a Watchlist first")}
            </span>
          )}
        >
          <p className="mx-auto max-w-xl text-sm text-text-muted">
            {t(
              "watchlists:overview.noWatchlist.description",
              "Use Create Watchlist above to set up a workspace before adding feeds, monitors, or reports."
            )}
          </p>
        </Empty>
      </div>
    )
  }

  if (loading && !data) {
    return (
      <div className="flex items-center justify-center py-16">
        <Spin size="large" />
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {modalHolder}
      {operation && (
        <DesignSystemAlert
          variant={operation.uncertain ? "warning" : "info"}
          title={
            <span role="status">
              {operation.uncertain
                ? t("watchlists:overview.operation.unknown", "Run request unconfirmed. Check Activity before trying again.")
                : operation.stage
                  ? operation.regenerate
                    ? t("watchlists:overview.operation.regenerate", "Audio regeneration requested · Run #{{id}}", { id: operation.runId })
                    : t("watchlists:overview.operation.retry", "Retry requested · {{stage}} · Run #{{id}}", {
                        stage: stageLabel(operation.stage, t), id: operation.runId
                      })
                  : t("watchlists:overview.operation.run", "Run #{{id}} · {{status}}", {
                      id: operation.runId,
                      status: operation.status
                        ? t(`watchlists:runs.statusLabels.${operation.status}`, operation.status)
                        : t("watchlists:overview.operation.accepted", "Accepted")
                    })}
              {" · "}<time dateTime={new Date(operation.at).toISOString()}>{new Date(operation.at).toLocaleTimeString()}</time>
            </span>
          }
          action={{
            label: t("watchlists:alerts.checkActivity", "Review Activity"),
            onClick: () => operation.runId ? handleOpenRun(operation.runId) : setActiveTab("runs")
          }}
        />
      )}
      {savedBriefing && savedBriefing.watchlistId === selectedWatchlistId && (
        <DesignSystemAlert
          variant="success"
          title={
            <span role="status">
              {savedBriefing.manual
                ? t("watchlists:overview.manualSaved", "Saved for manual use. No automatic checks. Choose Run now in Monitors to create a report.")
                : savedBriefing.nextRun
                  ? t("watchlists:overview.scheduledNext", "Briefing scheduled. Next local check {{date}}. Find editions in Reports.", { date: new Date(savedBriefing.nextRun).toLocaleString() })
                  : t("watchlists:overview.scheduledSaved", "Briefing scheduled. Check Monitors for the next run and Reports for editions.")}
            </span>
          }
        >
          <div className="mt-2 flex flex-wrap items-center gap-2">
            <Button size="small" onClick={() => handleReviewDeliverySettings(savedBriefing.jobId)}>
              {t("watchlists:overview.editFuture", "Edit future briefings")}
            </Button>
            {savedBriefing.manual && (
              <Button size="small" onClick={handleOpenJobs}>{t("watchlists:overview.openMonitors", "Open Monitors")}</Button>
            )}
            <Button size="small" type="text" onClick={() => setSavedBriefing(undefined)}>{t("watchlists:overview.dismissReceipt", "Dismiss")}</Button>
          </div>
        </DesignSystemAlert>
      )}
      <div
        className="sr-only"
        role="status"
        aria-live="polite"
        aria-atomic="true"
        data-testid="watchlists-overview-live-polite"
      >
        {politeAnnouncement}
      </div>
      <div
        className="sr-only"
        role="alert"
        aria-live="assertive"
        aria-atomic="true"
        data-testid="watchlists-overview-live-assertive"
      >
        {assertiveAnnouncement}
      </div>

      {data && (
        <LatestBriefing
          projection={data.latestBriefing}
          emptyJobId={data.jobs.nextActiveJob?.id}
          nextRunAt={data.jobs.nextActiveJob?.nextRunAt}
          timezone={data.jobs.nextActiveJob?.timezone}
          onPlay={() => undefined}
          onOpenReport={handleOpenBriefingReport}
          onInspectRun={handleOpenRun}
          onRetryStage={handleRetryBriefingStage}
          onRegenerate={handleRegenerateBriefing}
          startingRun={startingRun}
          checkingFeeds={checkingFeeds}
          pendingStage={pendingStage}
          onTestNow={handleTestLatest}
          onViewReports={handleOpenAttentionOutputs}
          onReviewDeliverySettings={handleReviewDeliverySettings}
          onEditBriefing={handleReviewDeliverySettings}
          onCheckFeedsOnly={hasSources ? () => void handleCheckFeedsOnly() : undefined}
          onSetupBriefing={(data.jobs.nextActiveJob || data.latestBriefing) ? openPipelineSetup : undefined}
        />
      )}

      {error && (
        <DesignSystemAlert
          variant="error"
          title={error}
          action={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void overviewQuery.refetch()
          }}
        />
      )}

      {data && isNewWatchlist && (
        <section
          className="flex flex-wrap items-center gap-3 rounded-xl border border-dashed border-border p-4"
          data-testid="watchlists-overview-first-run"
        >
          <p className="m-0 text-sm text-text-muted">
            {t("watchlists:overview.firstRun.other", "Or start with feeds and set up the briefing later.")}
          </p>
          <Button onClick={handleAddFirstFeed}>
            {t("watchlists:overview.firstRun.addFeed", "Add a feed")}
          </Button>
          <Button onClick={handleImportFeeds} data-testid="watchlists-overview-import-feeds">
            {t("watchlists:overview.firstRun.importFeeds", "Import feeds")}
          </Button>
        </section>
      )}

      {data && !isNewWatchlist && data.sources.total > 0 && data.jobs.total === 0 && (
        <section
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-primary/30 bg-primary/5 p-4"
          data-testid="watchlists-overview-create-monitor-banner"
        >
          <div className="space-y-0.5">
            <p className="m-0 text-sm font-semibold text-text">
              {t(
                "watchlists:overview.noMonitorBanner.title",
                "You have {{count}} feeds ready — create a monitor to start collecting updates",
                { count: data.sources.total }
              )}
            </p>
            <p className="m-0 text-xs text-text-muted">
              {t(
                "watchlists:overview.noMonitorBanner.description",
                "Set a daily schedule and report format in one guided step."
              )}
            </p>
          </div>
          <Button
            type="primary"
            icon={<CalendarClock className="h-4 w-4" aria-hidden />}
            onClick={openPipelineSetup}
            data-testid="watchlists-overview-create-monitor-cta"
          >
            {t("watchlists:overview.noMonitorBanner.cta", "Create daily monitor for these feeds")}
          </Button>
        </section>
      )}

      {data && !isNewWatchlist && (
        <>
          {needsAttention ? (
            <section
              className="rounded-xl border border-border bg-surface p-4"
              aria-labelledby="watchlists-overview-attention-heading"
              data-testid="watchlists-overview-attention"
            >
              <h2 id="watchlists-overview-attention-heading" className="m-0 mb-3 flex items-center gap-2 text-base font-semibold text-text">
                <AlertTriangle className="h-4 w-4 text-warn" aria-hidden />
                {t("watchlists:overview.attention.heading", "Needs attention")}
              </h2>
              <div className="flex flex-wrap gap-2">
                {overviewBadges.sources > 0 && (
                  <Button onClick={handleOpenSources} data-testid="watchlists-overview-attention-sources">
                    {t("watchlists:overview.attention.sources", "Feeds need review ({{count}})", {
                      count: overviewBadges.sources
                    })}
                  </Button>
                )}
                {overviewBadges.runs > 0 && (
                  <Button onClick={handleOpenFailedRuns} data-testid="watchlists-overview-attention-runs">
                    {t("watchlists:overview.attention.runs", "Activity needs review ({{count}})", {
                      count: overviewBadges.runs
                    })}
                  </Button>
                )}
                {overviewBadges.outputs > 0 && (
                  <Button onClick={handleOpenAttentionOutputs} data-testid="watchlists-overview-attention-outputs">
                    {t("watchlists:overview.attention.outputs", "Reports need review ({{count}})", {
                      count: overviewBadges.outputs
                    })}
                  </Button>
                )}
                {overdueRun && (
                  <Button onClick={handleOpenJobs} data-testid="watchlists-overview-attention-overdue">
                    {describeNextRun(overdueRun, t)}
                  </Button>
                )}
                {data.jobs.attention > 0 && (
                  <Button onClick={handleOpenJobs} data-testid="watchlists-overview-attention-jobs">
                    {t("watchlists:overview.attention.jobs", "Monitors need schedule fixes ({{count}})", {
                      count: data.jobs.attention
                    })}
                  </Button>
                )}
              </div>

              {pausedSources.length > 0 && (
                <ul
                  className="m-0 mt-3 list-none divide-y divide-border p-0"
                  aria-label={t("watchlists:overview.attention.sources", "Feeds need review ({{count}})", { count: pausedSources.length })}
                  data-testid="watchlists-overview-paused-sources"
                >
                  {pausedSources.map((source) => {
                    const reason = formatPausedFeedReason(source.status)
                    const resuming = resumingSourceIds.includes(source.id)
                    return (
                      <li key={source.id} className="flex flex-wrap items-center justify-between gap-2 py-2 text-sm">
                        <span className="min-w-0 flex flex-wrap items-center gap-2">
                          <span className="font-medium text-text">{source.name}</span>
                          <Badge variant="warning" size="sm">{reason}</Badge>
                        </span>
                        <span className="flex items-center gap-1.5">
                          <Button
                            size="small"
                            type="primary"
                            loading={resuming}
                            aria-label={`${t("common:resume", "Resume")}: ${source.name}`}
                            data-testid={`watchlists-overview-resume-source-${source.id}`}
                            onClick={() => void handleResumePausedSource(source)}
                          >
                            {t("common:resume", "Resume")}
                          </Button>
                          <Button
                            size="small"
                            aria-label={`${t("common:edit", "Edit")}: ${source.name}`}
                            data-testid={`watchlists-overview-edit-source-${source.id}`}
                            onClick={() => handleEditPausedSource(source.id)}
                          >
                            {t("common:edit", "Edit")}
                          </Button>
                        </span>
                      </li>
                    )
                  })}
                </ul>
              )}

              {problemRuns.length > 0 && (
                <ul className="m-0 mt-3 list-none divide-y divide-border p-0" aria-label={t("watchlists:overview.failedRuns.title", "Recent failed runs")}>
                  {problemRuns.map((run) => {
                    const monitor = run.job_name ||
                      t("watchlists:overview.failedRuns.jobFallback", "Monitor #{{id}}", { id: run.job_id })
                    return (
                      <li key={run.id} className="flex flex-wrap items-center justify-between gap-2 py-2 text-sm">
                        <span className="min-w-0">
                          <span className="inline-flex flex-wrap items-center gap-2">
                            <StatusTag status={run.status} size="small" />
                            <span className="font-medium text-text">{monitor}</span>
                            {run.finished_at && (
                              <span className="text-xs text-text-muted">{formatRelativeTime(run.finished_at, t)}</span>
                            )}
                          </span>
                          {run.error_msg && <span className="block text-text-muted">{run.error_msg}</span>}
                        </span>
                        <Button
                          size="small"
                          type="link"
                          className="!text-primaryStrong dark:!text-primary"
                          aria-label={t("watchlists:overview.failedRuns.viewRunAria", "View run: {{monitor}}", { monitor })}
                          onClick={() => handleOpenRun(run.id)}
                        >
                          {t("watchlists:overview.latest.actions.inspect", "Inspect")}
                        </Button>
                      </li>
                    )
                  })}
                </ul>
              )}
            </section>
          ) : (
            <p
              className="m-0 flex items-center gap-2 text-sm text-text-muted"
              role="status"
              data-testid="watchlists-overview-all-clear"
            >
              <CheckCircle2 className="h-4 w-4 text-success" aria-hidden />
              {data.jobs.nextRunAt
                ? t("watchlists:overview.allClear.healthy", "All feeds and monitors are healthy.")
                : t("watchlists:overview.allClear.manual", "No problems found. No monitor is scheduled to run.")}
            </p>
          )}

          <div className="grid gap-3 sm:grid-cols-3" data-testid="watchlists-overview-stats">
            <OverviewStat
              icon={<Newspaper className="h-4 w-4" aria-hidden />}
              label={t("watchlists:overview.cards.items.title", "Unread Updates")}
              value={
                data.items.unread === 0
                  ? t("watchlists:overview.stats.allCaughtUp", "All caught up")
                  : t("watchlists:overview.stats.unread", "{{count}} unread", { count: data.items.unread })
              }
              onClick={handleOpenItems}
            />
            <OverviewStat
              icon={<BellRing className="h-4 w-4" aria-hidden />}
              label={t("watchlists:overview.alertHealth.contentTitle", "Open Alerts")}
              value={
                (data.alerts?.unread || 0) === 0
                  ? t("watchlists:overview.stats.noOpenAlerts", "None open")
                  : t("watchlists:overview.stats.unread", "{{count}} unread", { count: data.alerts?.unread || 0 })
              }
              onClick={handleOpenAlerts}
              testId="watchlists-overview-content-alerts"
            />
            <OverviewStat
              icon={<CalendarClock className="h-4 w-4" aria-hidden />}
              label={t("watchlists:overview.cards.jobs.title", "Next Scheduled Check")}
              value={data.jobs.nextRunAt
                ? describeNextRun(data.jobs.nextRunAt, t, { compact: true })
                : t("watchlists:overview.cards.jobs.noNextRun", "No upcoming schedules")}
              detail={t("watchlists:overview.stats.monitorsActive", "{{active}} of {{total}} active", {
                active: data.jobs.active,
                total: data.jobs.total
              })}
              onClick={handleOpenJobs}
            />
          </div>
        </>
      )}


      <PipelineWizard
        open={pipelineSetupOpen}
        watchlistId={selectedWatchlistId}
        sessionKey={pipelineSessionKey}
        initialDraft={pipelineInitialDraft}
        sources={pipelineSources}
        sourcesLoading={pipelineSourcesLoading}
        submitting={pipelineSetupSubmitting}
        previewLoading={pipelinePreviewLoading}
        previewError={pipelinePreviewError}
        previewRendered={pipelinePreviewRendered}
        previewRunId={pipelinePreviewRunId}
        previewWarnings={pipelinePreviewWarnings}
        submitError={pipelineSetupError}
        onCancel={closePipelineSetup}
        onSaveDraft={(draft) => setPipelineInitialDraft(draft)}
        onTest={testPipeline}
        onActivate={activatePipeline}
        onTestSource={testPipelineSource}
        onPreviewSchedule={previewPipelineSchedule}
        onPreview={(draft) => {
          void generatePipelineTemplatePreview(draft)
        }}
      />
    </div>
  )
}
