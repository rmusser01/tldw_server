import * as watchlistsService from "@/services/watchlists"
import {
  fetchScrapedItems,
  fetchWatchlistContentAlerts,
  fetchWatchlistJobs,
  fetchWatchlistOutputs,
  fetchWatchlistRuns,
  fetchWatchlistSources,
  getLatestWatchlistBriefing
} from "@/services/watchlists"
import type {
  PaginatedResponse,
  WatchlistBriefingProjection,
  WatchlistJob,
  WatchlistOutput,
  WatchlistRun,
  WatchlistsOverviewApiSummary,
  WatchlistSource
} from "@/types/watchlists"

const OVERVIEW_PAGE_SIZE = 200
const OVERVIEW_MAX_PAGES = 15

const HEALTHY_SOURCE_STATUSES = new Set([
  "ok",
  "healthy",
  "ready",
  "running",
  "pending",
  "queued"
])

const DEGRADED_SOURCE_STATUSES = new Set([
  "backoff",
  "deferred",
  "stale",
  "warning",
  "error",
  "failed",
  "unreachable",
  "forum_disabled"
])

export type SourceHealthBucket = "healthy" | "degraded" | "inactive" | "unknown"
export type OverviewHealthStatus = "healthy" | "attention" | "inactive" | "unknown"

export interface WatchlistsOverviewFailedRun extends WatchlistRun {
  job_name?: string
}

export interface WatchlistsOverviewAttention {
  total: number
  sources: number
  jobs: number
  runs: number
  outputs: number
}

export interface WatchlistsOverviewTabBadges {
  sources: number
  runs: number
  outputs: number
}

export interface WatchlistsOverviewHealthModel {
  statuses: {
    sources: OverviewHealthStatus
    jobs: OverviewHealthStatus
    runs: OverviewHealthStatus
    outputs: OverviewHealthStatus
  }
  attention: WatchlistsOverviewAttention
  tabBadges: WatchlistsOverviewTabBadges
}

export interface WatchlistsOverviewData {
  fetchedAt: string
  latestBriefing: WatchlistBriefingProjection | null
  sources: {
    total: number
    healthy: number
    degraded: number
    inactive: number
    unknown: number
  }
  pausedSources?: WatchlistSource[]
  jobs: {
    total: number
    active: number
    nextRunAt: string | null
    nextActiveJob: {
      id: number
      nextRunAt: string | null
      timezone: string
    } | null
    attention: number
  }
  items: {
    unread: number
    reviewRequired?: boolean
  }
  alerts: {
    unread: number
  }
  runs: {
    running: number
    pending: number
    failed: number
    partial?: number
    succeeded?: number
    sourceErrors?: number
    zeroItemSourceErrors?: number
    recentFailed: WatchlistsOverviewFailedRun[]
    recentProblemRuns?: WatchlistsOverviewFailedRun[]
  }
  outputs: {
    total: number
    expired: number
    deliveryIssues: number
    audioIssues?: number
    attention: number
  }
  health: WatchlistsOverviewHealthModel
  systemHealth: "healthy" | "degraded"
}

export interface FetchWatchlistsOverviewParams {
  watchlist_id?: number
}

const normalizeStatus = (value: string | null | undefined): string =>
  String(value || "")
    .trim()
    .toLowerCase()
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")

const normalizeStatusKey = (value: string | null | undefined): string =>
  normalizeStatus(value).replace(/\s+/g, "_")

const asFiniteNumber = (value: unknown, fallback = 0): number => {
  const numeric = Number(value)
  return Number.isFinite(numeric) ? numeric : fallback
}

const parseEpochMs = (value: string | null | undefined): number | null => {
  if (!value) return null
  const parsed = Date.parse(value)
  return Number.isFinite(parsed) ? parsed : null
}

const DELIVERY_ATTENTION_STATUSES = new Set([
  "failed",
  "error",
  "partial",
  "partially delivered",
  "warning"
])

const AUDIO_ATTENTION_STATUSES = new Set([
  "enqueue_failed",
  "failed",
  "error",
  "configuration_required",
  "queue_unavailable"
])

const asRecord = (value: unknown): Record<string, unknown> | null => {
  if (typeof value === "object" && value !== null && !Array.isArray(value)) {
    return value as Record<string, unknown>
  }
  return null
}

const isDeliveryAttentionStatus = (value: unknown): boolean => {
  if (typeof value !== "string") return false
  return DELIVERY_ATTENTION_STATUSES.has(normalizeStatus(value))
}

const hasDeliveryIssue = (metadata: unknown): boolean => {
  const record = asRecord(metadata)
  if (!record) return false
  if (isDeliveryAttentionStatus(record.delivery_status)) {
    return true
  }
  const deliveries = record.deliveries
  if (typeof deliveries === "string") {
    return isDeliveryAttentionStatus(deliveries)
  }
  if (Array.isArray(deliveries)) {
    return deliveries.some((entry) => {
      if (typeof entry === "string") {
        return isDeliveryAttentionStatus(entry)
      }
      const entryRecord = asRecord(entry)
      return (
        isDeliveryAttentionStatus(entryRecord?.status) ||
        isDeliveryAttentionStatus(entryRecord?.delivery_status)
      )
    })
  }
  const deliveriesRecord = asRecord(deliveries)
  if (deliveriesRecord) {
    return Object.values(deliveriesRecord).some((entry) => {
      if (typeof entry === "string") {
        return isDeliveryAttentionStatus(entry)
      }
      const entryRecord = asRecord(entry)
      return (
        isDeliveryAttentionStatus(entryRecord?.status) ||
        isDeliveryAttentionStatus(entryRecord?.delivery_status)
      )
    })
  }
  return false
}

const hasAudioOutputIssue = (metadata: unknown): boolean => {
  const record = asRecord(metadata)
  if (!record) return false
  const audio = asRecord(record.audio)
  const requested =
    record.audio_briefing_requested === true ||
    record.generate_audio === true ||
    audio?.requested === true ||
    audio?.enabled === true
  const statusValue =
    (record.audio_briefing_status as string | null | undefined) ||
    (record.audio_status as string | null | undefined) ||
    (audio?.status as string | null | undefined)
  const normalized = normalizeStatusKey(statusValue)
  if (AUDIO_ATTENTION_STATUSES.has(normalized)) {
    return true
  }
  return requested && normalized === "skipped"
}

const getSourceErrorCount = (run: Pick<WatchlistRun, "stats">): number => {
  const stats = asRecord(run.stats)
  if (!stats) return 0
  const explicitCount = asFiniteNumber(stats.source_errors, 0)
  if (explicitCount > 0) return explicitCount
  const statuses = stats.source_statuses
  if (!Array.isArray(statuses)) return 0
  return statuses.filter((entry) => {
    const normalized = String(asRecord(entry)?.status || "").trim().toLowerCase()
    return normalized.startsWith("error") || normalized.startsWith("partial:")
  }).length
}

const isZeroItemSourceErrorRun = (run: Pick<WatchlistRun, "stats">): boolean => {
  if (getSourceErrorCount(run) <= 0) return false
  const stats = asRecord(run.stats)
  return asFiniteNumber(stats?.items_ingested, 0) <= 0
}

const fetchAllPages = async <T>(
  fetchPage: (params: { page: number; size: number }) => Promise<PaginatedResponse<T>>
): Promise<{ items: T[]; total: number }> => {
  let page = 1
  let total = 0
  const items: T[] = []

  while (page <= OVERVIEW_MAX_PAGES) {
    const response = await fetchPage({ page, size: OVERVIEW_PAGE_SIZE })
    const pageItems = Array.isArray(response.items) ? response.items : []
    if (page === 1) {
      total = asFiniteNumber(response.total, pageItems.length)
    }
    items.push(...pageItems)

    const reachedTotal = total > 0 && items.length >= total
    const hasMoreByFlag = response.has_more === true
    const hasMoreBySize = pageItems.length >= OVERVIEW_PAGE_SIZE
    if (!pageItems.length || reachedTotal || (!hasMoreByFlag && !hasMoreBySize)) {
      break
    }
    page += 1
  }

  return {
    items,
    total: total > 0 ? total : items.length
  }
}

export const classifySourceHealth = (
  source: WatchlistSource,
  nowMs: number = Date.now()
): SourceHealthBucket => {
  const normalized = normalizeStatus(source.status)
  // The server pauses a feed after repeated failures; that needs the user, unlike one they switched off.
  if (normalized.startsWith("paused")) return "degraded"
  if (!source.active) return "inactive"
  const consecErrors = asFiniteNumber(source.consec_errors, 0)
  if (consecErrors > 0) return "degraded"
  if (normalized.startsWith("not modified") || normalized.startsWith("304") || normalized === "deferred") {
    return "healthy"
  }
  const deferUntilMs = parseEpochMs(source.defer_until)
  if (deferUntilMs != null && deferUntilMs > nowMs) return "degraded"
  if (!normalized) return "unknown"
  if (normalized.startsWith("error") || normalized.startsWith("partial")) return "degraded"
  if (HEALTHY_SOURCE_STATUSES.has(normalized)) return "healthy"
  if (DEGRADED_SOURCE_STATUSES.has(normalized)) return "degraded"
  return "unknown"
}

export const getEarliestNextRunAt = (
  jobs: Pick<WatchlistJob, "active" | "next_run_at">[]
): string | null => {
  let earliestMs: number | null = null
  let earliestIso: string | null = null

  jobs.forEach((job) => {
    if (!job.active || !job.next_run_at) return
    const epochMs = parseEpochMs(job.next_run_at)
    if (epochMs == null) return
    if (earliestMs == null || epochMs < earliestMs) {
      earliestMs = epochMs
      earliestIso = job.next_run_at
    }
  })

  return earliestIso
}

const getEarliestActiveJob = (jobs: WatchlistJob[]): WatchlistsOverviewData["jobs"]["nextActiveJob"] => {
  const active = jobs.filter((job) => job.active)
  if (!active.length) return null
  const scheduled = active
    .map((job) => ({ job, epochMs: parseEpochMs(job.next_run_at) }))
    .filter((entry): entry is { job: WatchlistJob; epochMs: number } => entry.epochMs !== null)
    .sort((left, right) => left.epochMs - right.epochMs)
  const job = scheduled[0]?.job || active[0]
  return {
    id: job.id,
    nextRunAt: job.next_run_at || null,
    timezone: job.timezone || "UTC"
  }
}

export const classifyOutputsAttention = (
  outputs: Pick<WatchlistOutput, "id" | "expired" | "metadata">[]
): { expired: number; deliveryIssues: number; audioIssues: number; attention: number } => {
  let expired = 0
  let deliveryIssues = 0
  let audioIssues = 0
  const attentionIds = new Set<number>()

  outputs.forEach((output) => {
    if (output.expired) {
      expired += 1
      attentionIds.add(output.id)
    }
    if (hasDeliveryIssue(output.metadata)) {
      deliveryIssues += 1
      attentionIds.add(output.id)
    }
    if (hasAudioOutputIssue(output.metadata)) {
      audioIssues += 1
      attentionIds.add(output.id)
    }
  })

  return {
    expired,
    deliveryIssues,
    audioIssues,
    attention: attentionIds.size
  }
}

export const buildOverviewHealthModel = (params: {
  sources: { total: number; degraded: number; inactive: number }
  jobs: { total: number; active: number; attention: number }
  runs: {
    running: number
    pending: number
    failed: number
    partial?: number
    succeeded?: number
    attention?: number
  }
  outputs: { total: number; attention: number }
}): WatchlistsOverviewHealthModel => {
  const sourcesStatus: OverviewHealthStatus =
    params.sources.degraded > 0
      ? "attention"
      : params.sources.total > 0 && params.sources.inactive >= params.sources.total
        ? "inactive"
        : params.sources.total > 0
          ? "healthy"
          : "unknown"

  const jobsStatus: OverviewHealthStatus =
    params.jobs.attention > 0
      ? "attention"
      : params.jobs.total > 0 && params.jobs.active <= 0
        ? "inactive"
        : params.jobs.total > 0
          ? "healthy"
          : "unknown"

  const runsAttention = params.runs.attention ?? params.runs.failed + (params.runs.partial ?? 0)
  const runsStatus: OverviewHealthStatus =
    runsAttention > 0
      ? "attention"
      : params.runs.running + params.runs.pending + (params.runs.succeeded ?? 0) > 0
        ? "healthy"
        : "unknown"

  const outputsStatus: OverviewHealthStatus =
    params.outputs.attention > 0
      ? "attention"
      : params.outputs.total > 0
        ? "healthy"
        : "unknown"

  const attention: WatchlistsOverviewAttention = {
    sources: Math.max(0, params.sources.degraded),
    jobs: Math.max(0, params.jobs.attention),
    runs: Math.max(0, runsAttention),
    outputs: Math.max(0, params.outputs.attention),
    total: 0
  }
  attention.total = attention.sources + attention.jobs + attention.runs + attention.outputs

  return {
    statuses: {
      sources: sourcesStatus,
      jobs: jobsStatus,
      runs: runsStatus,
      outputs: outputsStatus
    },
    attention,
    tabBadges: {
      sources: attention.sources,
      runs: attention.runs,
      outputs: attention.outputs
    }
  }
}

export const getOverviewTabBadges = (
  model: WatchlistsOverviewHealthModel | null | undefined
): WatchlistsOverviewTabBadges => {
  if (!model) {
    return {
      sources: 0,
      runs: 0,
      outputs: 0
    }
  }
  return model.tabBadges
}

const mapOverviewApiSummary = async (
  summary: WatchlistsOverviewApiSummary,
  scopedParams: { watchlist_id?: number },
  signal?: AbortSignal
): Promise<WatchlistsOverviewData> => {
  const sourcesTotal = asFiniteNumber(summary.sources?.total, 0)
  const sourcesHealthy = asFiniteNumber(summary.sources?.healthy, 0)
  const sourcesPaused = asFiniteNumber(summary.sources?.paused, 0)
  const sourcesDegraded = asFiniteNumber(summary.sources?.degraded, 0) + sourcesPaused
  const sourcesInactive = asFiniteNumber(summary.sources?.inactive, 0)
  const sourcesUnknown = asFiniteNumber(
    summary.sources?.unknown,
    Math.max(0, sourcesTotal - sourcesHealthy - sourcesDegraded - sourcesInactive)
  )
  const pausedSources = Array.isArray(summary.paused_sources) ? summary.paused_sources : []

  const jobsTotal = asFiniteNumber(summary.jobs?.total, 0)
  const jobsActive = asFiniteNumber(summary.jobs?.active, 0)
  const jobsAttention = asFiniteNumber(
    summary.jobs?.attention ?? summary.jobs?.without_schedule,
    0
  )
  const nextActiveJob = summary.jobs?.next_active_job
    ? {
        id: summary.jobs.next_active_job.id,
        nextRunAt: summary.jobs.next_active_job.next_run_at ?? null,
        timezone: summary.jobs.next_active_job.timezone || "UTC"
      }
    : null
  const nextRunAt = summary.jobs?.next_run_at ?? nextActiveJob?.nextRunAt ?? null

  const unreadItems = asFiniteNumber(summary.items?.unread, 0)
  const unreadAlerts = asFiniteNumber(summary.alerts?.unread, 0)

  const runsTotal = asFiniteNumber(summary.runs?.total, 0)
  const running = asFiniteNumber(summary.runs?.running, 0)
  const pending = asFiniteNumber(summary.runs?.pending, 0)
  const failed = asFiniteNumber(summary.runs?.failed, 0)
  const partial = asFiniteNumber(summary.runs?.partial, 0)
  const succeeded = asFiniteNumber(
    summary.runs?.succeeded,
    Math.max(0, runsTotal - running - pending - failed - partial)
  )
  const sourceErrors = asFiniteNumber(
    summary.runs?.source_errors ?? summary.runs?.source_error_runs,
    0
  )
  const recentFailedCount =
    typeof summary.runs?.recent_failed === "number"
      ? asFiniteNumber(summary.runs.recent_failed, 0)
      : failed
  const recentPartialCount =
    typeof summary.runs?.recent_partial === "number"
      ? asFiniteNumber(summary.runs.recent_partial, 0)
      : partial
  const recentSourceErrors =
    typeof summary.runs?.recent_source_error_runs === "number"
      ? asFiniteNumber(summary.runs.recent_source_error_runs, 0)
      : sourceErrors
  const zeroItemSourceErrors = asFiniteNumber(summary.runs?.zero_item_source_errors, 0)
  const recentProblemRuns = Array.isArray(summary.runs?.recent_problem_runs)
    ? summary.runs.recent_problem_runs
    : Array.isArray(summary.runs?.recent_failed)
      ? summary.runs.recent_failed
      : []
  const recentFailed = Array.isArray(summary.runs?.recent_failed)
    ? summary.runs.recent_failed
    : recentProblemRuns

  const outputsTotal = asFiniteNumber(summary.outputs?.total, 0)
  const outputsExpired = asFiniteNumber(summary.outputs?.expired, 0)
  const outputsDeliveryIssues = asFiniteNumber(summary.outputs?.delivery_issues, 0)
  const outputsAudioIssues = asFiniteNumber(summary.outputs?.audio_issues, 0)
  const outputsAttention = asFiniteNumber(
    summary.outputs?.attention,
    outputsExpired + outputsDeliveryIssues + outputsAudioIssues
  )

  const latestBriefing =
    summary.latest_briefing !== undefined
      ? summary.latest_briefing
      : await getLatestWatchlistBriefing(scopedParams, signal)

  const runsAttention =
    recentFailedCount +
    recentPartialCount +
    Math.max(0, recentSourceErrors - recentPartialCount)
  const health = buildOverviewHealthModel({
    sources: {
      total: sourcesTotal,
      degraded: sourcesDegraded,
      inactive: sourcesInactive
    },
    jobs: {
      total: jobsTotal,
      active: jobsActive,
      attention: jobsAttention
    },
    runs: {
      running,
      pending,
      failed: recentFailedCount,
      partial: recentPartialCount,
      succeeded,
      attention: runsAttention
    },
    outputs: {
      total: outputsTotal,
      attention: outputsAttention
    }
  })

  return {
    fetchedAt: summary.fetched_at || new Date().toISOString(),
    latestBriefing,
    sources: {
      total: sourcesTotal,
      healthy: sourcesHealthy,
      degraded: sourcesDegraded,
      inactive: sourcesInactive,
      unknown: sourcesUnknown
    },
    pausedSources,
    jobs: {
      total: jobsTotal,
      active: jobsActive,
      nextRunAt,
      nextActiveJob,
      attention: jobsAttention
    },
    items: {
      unread: unreadItems
    },
    alerts: {
      unread: unreadAlerts
    },
    runs: {
      running,
      pending,
      failed,
      partial,
      succeeded,
      sourceErrors,
      zeroItemSourceErrors,
      recentFailed,
      recentProblemRuns
    },
    outputs: {
      total: outputsTotal,
      expired: outputsExpired,
      deliveryIssues: outputsDeliveryIssues,
      audioIssues: outputsAudioIssues,
      attention: outputsAttention
    },
    health,
    systemHealth: health.attention.total > 0 ? "degraded" : "healthy"
  }
}

const resolveOverviewSummaryFetcher = ():
  | typeof watchlistsService.fetchWatchlistsOverviewSummary
  | null => {
  try {
    if (
      !Object.prototype.hasOwnProperty.call(
        watchlistsService,
        "fetchWatchlistsOverviewSummary"
      )
    ) {
      return null
    }
    const fn = watchlistsService.fetchWatchlistsOverviewSummary
    return typeof fn === "function" ? fn : null
  } catch {
    return null
  }
}

const tryFetchServerOverviewSummary = async (
  scopedParams: { watchlist_id?: number },
  signal?: AbortSignal
): Promise<WatchlistsOverviewApiSummary | null> => {
  const fetcher = resolveOverviewSummaryFetcher()
  if (!fetcher) {
    return null
  }
  try {
    const summary = await fetcher(scopedParams, signal)
    if (!summary || typeof summary !== "object") {
      return null
    }
    if (!summary.sources && !summary.jobs && !summary.runs && !summary.outputs) {
      return null
    }
    return summary
  } catch (error) {
    const status = (error as { status?: number } | null)?.status
    if (status === 404 || status === 405 || status === 409 || status === 501) {
      return null
    }
    throw error
  }
}

export const fetchWatchlistsOverviewData = async (
  params: FetchWatchlistsOverviewParams = {},
  signal?: AbortSignal
): Promise<WatchlistsOverviewData> => {
  const scopedParams = params.watchlist_id != null
    ? { watchlist_id: params.watchlist_id }
    : {}

  const serverSummary = await tryFetchServerOverviewSummary(scopedParams, signal)
  if (serverSummary) {
    return mapOverviewApiSummary(serverSummary, scopedParams, signal)
  }

  const unreadAlertsRequest = params.watchlist_id != null
    ? fetchWatchlistContentAlerts(params.watchlist_id, { status: "unread", page: 1, size: 1 }, signal)
    : Promise.resolve({ items: [], total: 0 })
  const [
    sourcesResult,
    jobsResult,
    unreadResult,
    unreadAlertsResult,
    runningResult,
    pendingResult,
    failedResult,
    recentRunsResult,
    outputsResult,
    latestBriefing
  ] = await Promise.all([
    fetchAllPages((pageParams) => fetchWatchlistSources({ ...scopedParams, ...pageParams }, signal)),
    fetchAllPages((pageParams) => fetchWatchlistJobs({ ...scopedParams, ...pageParams }, signal)),
    fetchScrapedItems({ ...scopedParams, is_read: false, page: 1, size: 1 }, signal).catch((error) => {
      if (error?.status === 409) return null
      throw error
    }),
    unreadAlertsRequest,
    fetchWatchlistRuns({ ...scopedParams, q: "running", page: 1, size: 1 }, signal),
    fetchWatchlistRuns({ ...scopedParams, q: "pending", page: 1, size: 1 }, signal),
    fetchWatchlistRuns({ ...scopedParams, q: "failed", page: 1, size: 5 }, signal),
    fetchWatchlistRuns({ ...scopedParams, page: 1, size: 10 }, signal),
    fetchWatchlistOutputs({ ...scopedParams, page: 1, size: 100 }, signal),
    getLatestWatchlistBriefing(scopedParams, signal)
  ])

  let healthy = 0
  let degraded = 0
  let inactive = 0
  let unknown = 0
  const pausedSources: WatchlistSource[] = []

  sourcesResult.items.forEach((source) => {
    if (normalizeStatus(source.status).startsWith("paused")) {
      pausedSources.push(source)
    }
    const bucket = classifySourceHealth(source)
    if (bucket === "healthy") healthy += 1
    if (bucket === "degraded") degraded += 1
    if (bucket === "inactive") inactive += 1
    if (bucket === "unknown") unknown += 1
  })

  const jobs = Array.isArray(jobsResult.items) ? jobsResult.items : []
  const jobNameById = new Map<number, string>(
    jobs.map((job) => [job.id, job.name])
  )
  const activeJobs = jobs.filter((job) => job.active).length
  const jobsWithoutSchedule = jobs.filter(
    (job) =>
      job.active &&
      Boolean(job.schedule_expr?.trim() || job.wf_schedule_id?.trim()) &&
      parseEpochMs(job.next_run_at) == null
  ).length

  const unreadTotal = asFiniteNumber(unreadResult?.total, 0)
  const unreadAlertsTotal = asFiniteNumber(unreadAlertsResult.total, 0)
  const runningTotal = asFiniteNumber(runningResult.total, 0)
  const pendingTotal = asFiniteNumber(pendingResult.total, 0)
  const failedItems = Array.isArray(failedResult.items) ? failedResult.items : []
  const failedTotal = asFiniteNumber(failedResult.total, failedItems.length)
  const recentRuns = Array.isArray(recentRunsResult.items) ? recentRunsResult.items : []
  const partialRuns = recentRuns.filter((run) => normalizeStatus(run.status) === "partial")
  const succeededRuns = recentRuns.filter((run) => {
    const status = normalizeStatus(run.status)
    return status === "succeeded" || status === "completed"
  })
  const sourceErrorRuns = recentRuns.filter((run) => getSourceErrorCount(run) > 0)
  const zeroItemSourceErrorRuns = sourceErrorRuns.filter(isZeroItemSourceErrorRun)
  const nonFailedProblemRuns = recentRuns.filter((run) => {
    const status = normalizeStatus(run.status)
    return status !== "failed" && (status === "partial" || getSourceErrorCount(run) > 0)
  })

  const problemById = new Map<number, WatchlistsOverviewFailedRun>()
  ;[...failedItems, ...partialRuns].forEach((run) => {
    if (!problemById.has(run.id)) {
      problemById.set(run.id, {
        ...run,
        job_name: jobNameById.get(run.job_id)
      })
    }
  })
  const recentProblemRuns = Array.from(problemById.values())
    .sort((left, right) => {
      const leftTime = parseEpochMs(left.started_at || left.finished_at) ?? 0
      const rightTime = parseEpochMs(right.started_at || right.finished_at) ?? 0
      if (rightTime !== leftTime) return rightTime - leftTime
      return right.id - left.id
    })
    .slice(0, 5)
  const recentFailed = recentProblemRuns

  const outputs = Array.isArray(outputsResult.items) ? outputsResult.items : []
  const outputsTotals = classifyOutputsAttention(outputs)
  const outputsTotal = asFiniteNumber(outputsResult.total, outputs.length)

  const health = buildOverviewHealthModel({
    sources: {
      total: asFiniteNumber(sourcesResult.total, sourcesResult.items.length),
      degraded,
      inactive
    },
    jobs: {
      total: asFiniteNumber(jobsResult.total, jobs.length),
      active: activeJobs,
      attention: jobsWithoutSchedule
    },
    runs: {
      running: runningTotal,
      pending: pendingTotal,
      failed: failedTotal,
      partial: partialRuns.length,
      succeeded: succeededRuns.length,
      attention: failedTotal + nonFailedProblemRuns.length
    },
    outputs: {
      total: outputsTotal,
      attention: outputsTotals.attention
    }
  })

  const systemHealth: "healthy" | "degraded" =
    health.attention.total > 0 ? "degraded" : "healthy"

  return {
    fetchedAt: new Date().toISOString(),
    latestBriefing,
    sources: {
      total: asFiniteNumber(sourcesResult.total, sourcesResult.items.length),
      healthy,
      degraded,
      inactive,
      unknown
    },
    pausedSources,
    jobs: {
      total: asFiniteNumber(jobsResult.total, jobs.length),
      active: activeJobs,
      nextRunAt: getEarliestNextRunAt(jobs),
      nextActiveJob: getEarliestActiveJob(jobs),
      attention: jobsWithoutSchedule
    },
    items: {
      unread: unreadTotal,
      reviewRequired: unreadResult == null
    },
    alerts: {
      unread: unreadAlertsTotal
    },
    runs: {
      running: runningTotal,
      pending: pendingTotal,
      failed: failedTotal,
      partial: partialRuns.length,
      succeeded: succeededRuns.length,
      sourceErrors: sourceErrorRuns.length,
      zeroItemSourceErrors: zeroItemSourceErrorRuns.length,
      recentFailed,
      recentProblemRuns
    },
    outputs: {
      total: outputsTotal,
      expired: outputsTotals.expired,
      deliveryIssues: outputsTotals.deliveryIssues,
      audioIssues: outputsTotals.audioIssues,
      attention: outputsTotals.attention
    },
    health,
    systemHealth
  }
}
