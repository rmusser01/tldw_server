import { DEFAULT_PRESET, DEFAULT_PRESETS } from "@/components/Common/QuickIngest/presets"
import { getSavedMediaIds } from "@/components/Common/QuickIngest/result-actions"
import type {
  ConferenceBatchMetadata,
  ConferenceItemMetadataOverride,
  DetectedMediaType,
  IngestPreset,
  PlaylistQueueMetadata,
  PresetConfig,
  QueueItemValidation,
  WizardProcessingState,
  WizardResultItem,
  WizardStep} from "@/components/Common/QuickIngest/types"
import { type FirstSourceQuickIngestKind,
  type QuickIngestOpenDetail,
isFirstSourceQuickIngestKind
} from "@/utils/quick-ingest-open"

import {
  type StateStorage,
  createJSONStorage,
  persist
} from "zustand/middleware"
import { createWithEqualityFn } from "zustand/traditional"
import type { ConferenceRetryRequestItem } from "@/services/tldw/conference-collections"
import { extractCompletedIngestJobPayload } from "@/services/tldw/ingest-job-results"

const STORAGE_KEY = "tldw-quick-ingest-session"

export type QuickIngestSessionLifecycle =
  | "draft"
  | "processing"
  | "completed"
  | "partial_failure"
  | "cancelled"
  | "interrupted"

export type PersistedQuickIngestTracking = {
  mode: "webui-direct" | "extension-runtime" | "unknown"
  sessionId?: string
  batchId?: string
  batchIds?: string[]
  collectionId?: string
  planKey?: string
  plannedItemIds?: string[]
  retryItems?: ConferenceRetryRequestItem[]
  jobIds?: number[]
  submittedItemIds?: string[]
  /** @deprecated use submittedItemIds */
  itemIds?: string[]
  jobIdToItemId?: Record<string, string>
  jobIdToCollectionItemId?: Record<string, string>
  durableMode?: "durable_collection" | "degraded" | "unknown"
  startedAt?: number
}

export type PersistedWizardQueueItem = {
  id: string
  kind?: string
  fileOrigin?: "upload" | "paste"
  fileName?: string
  name?: string
  key?: string
  size?: number
  type?: string
  lastModified?: number
  url?: string
  detectedType: DetectedMediaType
  icon: string
  fileSize: number
  mimeType?: string
  validation: QueueItemValidation
  playlist?: PlaylistQueueMetadata
  processAgain?: boolean
  sourceUrlEdited?: boolean
  conferenceOverride?: ConferenceItemMetadataOverride
  fileStub?: {
    key?: string
    instanceId?: string
    lastModified?: number
  }
}

export type QuickIngestTriggerSummary = {
  count: number
  label: string | null
  hadFailure: boolean
}

export type QuickIngestSessionBadge = {
  queueCount: number
  hasRecentFailure: boolean
}

export type QuickIngestSessionResultSummary = {
  status: "idle" | "success" | "error" | "cancelled"
  attemptedAt: number | null
  completedAt: number | null
  totalCount: number
  successCount: number
  failedCount: number
  cancelledCount: number
  firstMediaId: string | null
  primarySourceLabel: string | null
  errorMessage: string | null
}

export type QuickIngestSessionRecord = {
  id: string
  /** Verified server/principal identity; never contains credentials. */
  authorityKey?: string
  visibility: "visible" | "hidden"
  lifecycle: QuickIngestSessionLifecycle
  currentStep: WizardStep
  queueItems: PersistedWizardQueueItem[]
  selectedPreset: IngestPreset
  customBasePreset: Exclude<IngestPreset, "custom">
  presetConfig: PresetConfig
  customOptions: Partial<PresetConfig>
  processingState: WizardProcessingState
  results: WizardResultItem[]
  openDetail?: QuickIngestOpenDetail | null
  firstSourceAddMode?: FirstSourceQuickIngestKind | null
  conferenceBatchMetadata?: ConferenceBatchMetadata | null
  badge: QuickIngestSessionBadge
  resultSummary: QuickIngestSessionResultSummary
  tracking?: PersistedQuickIngestTracking
  errorMessage?: string | null
  createdAt: number
  updatedAt: number
  completedAt?: number | null
}

export type RecentImport = {
  id: string
  authorityKey: string
  sourceLabel: string
  sourceCount: number
  lifecycle: QuickIngestSessionLifecycle
  createdAt: number
  updatedAt: number
  completedAt: number | null
  batchIds: string[]
  jobIds: number[]
  savedMediaIds: number[]
  collectionId?: string | null
}

type QuickIngestSessionPersistedState = {
  recentImports: RecentImport[]
  session: QuickIngestSessionRecord | null
}

const isCustomBasePreset = (
  value: unknown
): value is Exclude<IngestPreset, "custom"> =>
  typeof value === "string" && value in DEFAULT_PRESETS

type QuickIngestSessionState = QuickIngestSessionPersistedState & {
  updateRecentImport: (
    id: string,
    patch: Pick<RecentImport, "lifecycle" | "savedMediaIds">
  ) => void
  authorityKey: string | null
  generation: number
  setAuthority: (key: string | null, retainSession?: boolean) => void
  triggerSummary: QuickIngestTriggerSummary
  createDraftSession: (
    seed?: Partial<QuickIngestSessionRecord>
  ) => QuickIngestSessionRecord
  upsertSession: (next: Partial<QuickIngestSessionRecord>) => void
  showSession: () => void
  hideSession: () => void
  markProcessingTracking: (tracking: PersistedQuickIngestTracking) => void
  markInterrupted: (reason?: string) => void
  clearSession: () => void
  replaceWithNewDraft: (
    seed?: Partial<QuickIngestSessionRecord>
  ) => QuickIngestSessionRecord
}

const INITIAL_PROCESSING_STATE: WizardProcessingState = {
  status: "idle",
  perItemProgress: [],
  elapsed: 0,
  estimatedRemaining: 0,
}

const INITIAL_RESULT_SUMMARY: QuickIngestSessionResultSummary = {
  status: "idle",
  attemptedAt: null,
  completedAt: null,
  totalCount: 0,
  successCount: 0,
  failedCount: 0,
  cancelledCount: 0,
  firstMediaId: null,
  primarySourceLabel: null,
  errorMessage: null,
}

const createMemoryStorage = (): StateStorage => ({
  getItem: () => null,
  setItem: () => {},
  removeItem: () => {},
})

const createSessionStorage = (): StateStorage => {
  if (typeof window === "undefined") {
    return createMemoryStorage()
  }
  let readable = false
  return {
    getItem: (name: string): string | null => {
      try {
        const value = window.sessionStorage.getItem(name)
      readable = true
        return value
      } catch (error) {
        readable = false
        throw error
      }
    },
    setItem: (name: string, value: string): void => {
      if (!readable) return
      try {
        const parsed = JSON.parse(value) as {
          state?: QuickIngestSessionPersistedState
        }
        if (!parsed?.state?.session&& !parsed?.state?.recentImports?.length) {
          window.sessionStorage.removeItem(name)
          return
        }
        window.sessionStorage.setItem(name, value)
      } catch {
        // Ignore storage write failures.
      }
    },
    removeItem: (name: string): void => {
      if (!readable) return
      try {
        window.sessionStorage.removeItem(name)
      } catch {
        // Ignore storage removal failures.
      }
    }}
}

const generateSessionId = (): string => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID()
  }
  return `qi-session-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

const normalizeStringIds = (values?: unknown[]): string[] =>
  Array.from(
    new Set(
      Array.isArray(values)
        ? values
            .map((value) => String(value || "").trim())
            .filter(Boolean)
        : []
    )
  )

const sanitizeTracking = (
  tracking?: PersistedQuickIngestTracking
): PersistedQuickIngestTracking | undefined => {
  if (!tracking) return undefined
  const batchIds = normalizeStringIds([
    ...(Array.isArray(tracking.batchIds) ? tracking.batchIds : []),
    tracking.batchId,
  ])
  const jobIds = Array.isArray(tracking.jobIds)
    ? tracking.jobIds
        .map((jobId) => Number(jobId))
        .filter((jobId) => Number.isFinite(jobId) && jobId > 0)
        .map((jobId) => Math.trunc(jobId))
    : undefined
  const submittedItemIds = normalizeStringIds([
    ...(Array.isArray(tracking.submittedItemIds)
      ? tracking.submittedItemIds
      : []),
    ...(Array.isArray(tracking.itemIds) ? tracking.itemIds : []),
  ])
  const plannedItemIds = normalizeStringIds(
    Array.isArray(tracking.plannedItemIds) ? tracking.plannedItemIds : []
  )
  const jobIdToItemIdEntries = Object.entries(tracking.jobIdToItemId || {})
    .map(([jobId, itemId]) => [String(jobId || "").trim(), String(itemId || "").trim()] as const)
    .filter(([jobId, itemId]) => jobId && itemId)
  const jobIdToCollectionItemIdEntries = Object.entries(
    tracking.jobIdToCollectionItemId || {}
  )
    .map(([jobId, itemId]) => [String(jobId || "").trim(), String(itemId || "").trim()] as const)
    .filter(([jobId, itemId]) => jobId && itemId)
  const normalizedMode =
    tracking.mode === "webui-direct" ||
    tracking.mode === "extension-runtime" ||
    tracking.mode === "unknown"
      ? tracking.mode
      : "unknown"

  return {
    mode: normalizedMode,
    sessionId: tracking.sessionId?.trim() || undefined,
    batchId:
      tracking.batchId?.trim() ||
      (batchIds.length > 0 ? batchIds[batchIds.length - 1] : undefined),
    batchIds: batchIds.length > 0 ? batchIds : undefined,
    collectionId: tracking.collectionId?.trim() || undefined,
    planKey: typeof tracking.planKey === "string" ? tracking.planKey.trim() || undefined : undefined,
    plannedItemIds: plannedItemIds.length > 0 ? plannedItemIds : undefined,
    retryItems: Array.isArray(tracking.retryItems)
      ? tracking.retryItems.map((item) => ({
          resultId: item.resultId,
          collectionItemId: item.collectionItemId,
          retryAttempt: item.retryAttempt,
          idempotencyKey: item.idempotencyKey,
        }))
      : undefined,
    jobIds: jobIds && jobIds.length > 0 ? Array.from(new Set(jobIds)) : undefined,
    submittedItemIds:
      submittedItemIds.length > 0 ? submittedItemIds : undefined,
    itemIds: submittedItemIds.length > 0 ? submittedItemIds : undefined,
    jobIdToItemId:
      jobIdToItemIdEntries.length > 0
        ? Object.fromEntries(jobIdToItemIdEntries)
        : undefined,
    jobIdToCollectionItemId:
      jobIdToCollectionItemIdEntries.length > 0
        ? Object.fromEntries(jobIdToCollectionItemIdEntries)
        : undefined,
    durableMode:
      tracking.durableMode === "durable_collection" ||
      tracking.durableMode === "degraded" ||
      tracking.durableMode === "unknown"
        ? tracking.durableMode
        : undefined,
    startedAt:
      typeof tracking.startedAt === "number" && Number.isFinite(tracking.startedAt)
        ? tracking.startedAt
        : undefined,
  }
}

const mergeTracking = (
  current?: PersistedQuickIngestTracking,
  incoming?: PersistedQuickIngestTracking
): PersistedQuickIngestTracking | undefined => {
  const base = sanitizeTracking(current)
  const next = sanitizeTracking(incoming)

  if (!base && !next) return undefined
  if (!base) return next
  if (!next) return base
  if (base.sessionId && next.sessionId && base.sessionId !== next.sessionId) {
    return next
  }

  return sanitizeTracking({
    mode: next.mode !== "unknown" ? next.mode : base.mode,
    sessionId: next.sessionId || base.sessionId,
    batchId: next.batchId || base.batchId,
    batchIds: [...(base.batchIds || []), ...(next.batchIds || [])],
    collectionId: next.collectionId || base.collectionId,
    planKey: next.planKey || base.planKey,
    retryItems: next.retryItems || base.retryItems,
    plannedItemIds: [
      ...(base.plannedItemIds || []),
      ...(next.plannedItemIds || []),
    ],
    jobIds: [...(base.jobIds || []), ...(next.jobIds || [])],
    submittedItemIds: [
      ...(base.submittedItemIds || base.itemIds || []),
      ...(next.submittedItemIds || next.itemIds || []),
    ],
    jobIdToItemId: {
      ...(base.jobIdToItemId || {}),
      ...(next.jobIdToItemId || {}),
    },
    jobIdToCollectionItemId: {
      ...(base.jobIdToCollectionItemId || {}),
      ...(next.jobIdToCollectionItemId || {}),
    },
    durableMode: next.durableMode || base.durableMode,
    startedAt: base.startedAt || next.startedAt,
  })
}

const sanitizeQueueItems = (
  queueItems?: PersistedWizardQueueItem[]
): PersistedWizardQueueItem[] => {
  if (!Array.isArray(queueItems)) return []

  return queueItems.map((item) => {
    const next: PersistedWizardQueueItem = {
      id: String(item?.id || generateSessionId()),
      kind: typeof item?.kind === "string" ? item.kind : undefined,
      fileOrigin: item?.fileOrigin === "upload" || item?.fileOrigin === "paste" ? item.fileOrigin : undefined,
      fileName:
        typeof item?.fileName === "string" ? item.fileName : undefined,
      name: typeof item?.name === "string" ? item.name : undefined,
      key: typeof item?.key === "string" ? item.key : undefined,
      size:
        typeof item?.size === "number" && Number.isFinite(item.size)
          ? item.size
          : undefined,
      type: typeof item?.type === "string" ? item.type : undefined,
      lastModified:
        typeof item?.lastModified === "number" &&
        Number.isFinite(item.lastModified)
          ? item.lastModified
          : undefined,
      url: typeof item?.url === "string" ? item.url : undefined,
      detectedType: item?.detectedType || "unknown",
      icon: item?.icon || "File",
      fileSize:
        typeof item?.fileSize === "number" && Number.isFinite(item.fileSize)
          ? item.fileSize
          : typeof item?.size === "number" && Number.isFinite(item.size)
            ? item.size
            : 0,
      mimeType:
        typeof item?.mimeType === "string"
          ? item.mimeType
          : typeof item?.type === "string"
            ? item.type
            : undefined,
      validation: item?.validation || { valid: true },
      processAgain: item?.processAgain === true,
      sourceUrlEdited: item?.sourceUrlEdited === true,
      playlist: item?.playlist,
      conferenceOverride: item?.conferenceOverride,
    }

    if (item?.fileStub) {
      next.fileStub = {
        key: item.fileStub.key,
        instanceId: item.fileStub.instanceId,
        lastModified:
          typeof item.fileStub.lastModified === "number" &&
          Number.isFinite(item.fileStub.lastModified)
            ? item.fileStub.lastModified
            : undefined,
      }
    }

    return next
  })
}

/** History keeps a host or filename only; pasted text and signed URL data stay out. */
export const recentImportSourceLabel = (
  item?: Pick<PersistedWizardQueueItem, "kind" | "url" | "fileName" | "name">
): string => {
  if (item?.kind === "text") return "Text"
  const sourceUrl =
    item?.url ||
    (/^https?:/i.test(item?.fileName || "") ? item?.fileName : undefined)
  if (sourceUrl) {
    try {
      const url = new URL(sourceUrl)
      return ["http:", "https:"].includes(url.protocol)
        ? url.hostname
        : "Source"
    } catch {
      return "Source"
    }
  }
  return (item?.fileName || item?.name || "Import")
    .split(/[\\/]/)
    .pop()!
    .slice(0, 120)
}

const positiveIds = (values: unknown[]): number[] =>
  Array.from(
    new Set(
      values.map(Number).filter((id) => Number.isSafeInteger(id) && id > 0)
    )
  )
const sanitizeRecentImports = (records: RecentImport[] = []): RecentImport[] =>
  records
    .filter(
      (item) =>
        item &&
        typeof item.authorityKey === "string" &&
        item.authorityKey &&
        typeof item.id === "string"
    )
    .map((item) => ({
      id: item.id,
      authorityKey: item.authorityKey,
      sourceLabel: recentImportSourceLabel({
        kind: "file",
        fileName: item.sourceLabel
      }),
      sourceCount: normalizeCountLike(item.sourceCount) || 0,
      lifecycle: item.lifecycle,
      createdAt: item.createdAt,
      updatedAt: item.updatedAt,
      completedAt: item.completedAt || null,
      batchIds: normalizeStringIds(item.batchIds),
      jobIds: positiveIds(item.jobIds || []),
      savedMediaIds: positiveIds(item.savedMediaIds || []),
      ...(typeof item.collectionId === "string" && item.collectionId.trim()
        ? { collectionId: item.collectionId.trim() }
        : {})
    }))
    .slice(0, 10)

const withRecentImport = (
  records: RecentImport[],
  session: QuickIngestSessionRecord | null
): RecentImport[] => {
  if (!session?.authorityKey || session.lifecycle === "draft") return records
  const previous = records.find(
    (item) =>
      item.id === session.id && item.authorityKey === session.authorityKey
  )
  const metadata: RecentImport = {
    id: session.id,
    authorityKey: session.authorityKey,
    sourceLabel: recentImportSourceLabel(session.queueItems[0]),
    sourceCount:
      session.queueItems.length ||
      session.resultSummary.totalCount ||
      session.results.length,
    lifecycle: session.lifecycle,
    createdAt: session.createdAt,
    updatedAt: session.updatedAt,
    completedAt: session.completedAt || null,
    batchIds: normalizeStringIds([
      ...(previous?.batchIds || []),
      ...(session.tracking?.batchIds || [])
    ]),
    jobIds: positiveIds([
      ...(previous?.jobIds || []),
      ...(session.tracking?.jobIds || [])
    ]),
    savedMediaIds: positiveIds(getSavedMediaIds(session.results)),
    ...(session.tracking?.collectionId || previous?.collectionId
      ? { collectionId: session.tracking?.collectionId || previous?.collectionId || null }
      : {})
  }
  return [metadata, ...records.filter((item) => item.id !== session.id)].slice(
    0,
    10
  )
}

const countTerminalFailures = (session: QuickIngestSessionRecord): number => {
  if (session.lifecycle === "partial_failure" || session.lifecycle === "interrupted") {
    return Math.max(
      1,
      session.resultSummary.failedCount ||
        session.results.filter((item) => item.status === "error").length
    )
  }
  return (
    session.resultSummary.failedCount ||
        session.results.filter((item) => item.status === "error").length
  )
}

const buildTriggerSummary = (
  session: QuickIngestSessionRecord | null
): QuickIngestTriggerSummary => {
  if (!session) {
    return {
      count: 0,
      label: null,
      hadFailure: false,
    }
  }

  const queueCount = session.queueItems.length
  const resultCount = session.results.length
  const progressCount =
    session.processingState.perItemProgress.length || queueCount || resultCount
  const failureCount = countTerminalFailures(session)
  const badgeCount = session.badge.queueCount

  switch (session.lifecycle) {
    case "draft":
      return {
        count: badgeCount || queueCount,
        label: badgeCount || queueCount ? `${badgeCount || queueCount} queued` : null,
        hadFailure: session.badge.hasRecentFailure,
      }
    case "processing":
      return {
        count: progressCount,
        label: progressCount > 0 ? `${progressCount} processing` : "Processing",
        hadFailure: false,
      }
    case "completed":
      return {
        count: resultCount || queueCount,
        label: `${resultCount || queueCount} completed`,
        hadFailure: false,
      }
    case "partial_failure":
      return {
        count: failureCount || resultCount || queueCount,
        label: `${failureCount || resultCount || queueCount} failed`,
        hadFailure: true,
      }
    case "cancelled":
      return {
        count: resultCount || queueCount,
        label: `${resultCount || queueCount} cancelled`,
        hadFailure: false,
      }
    case "interrupted":
      return {
        count: failureCount || progressCount,
        label: "Ingest interrupted",
        hadFailure: true,
      }
    default:
      return {
        count: 0,
        label: null,
        hadFailure: false,
      }
  }
}

const sanitizeSession = (
  session: QuickIngestSessionRecord | null
): QuickIngestSessionRecord | null => {
  if (!session || typeof session.authorityKey !== "string" || !session.authorityKey.trim()) return null

  const createdAt =
    typeof session.createdAt === "number" && Number.isFinite(session.createdAt)
      ? session.createdAt
      : Date.now()
  const updatedAt =
    typeof session.updatedAt === "number" && Number.isFinite(session.updatedAt)
      ? session.updatedAt
      : createdAt

  const customBasePreset = isCustomBasePreset(session.customBasePreset)
    ? session.customBasePreset
    : DEFAULT_PRESET
  // Older wizards let a running import persist an editable draft step.
  const restoreProcessingStep = session.lifecycle === "processing" && session.tracking &&
    session.processingState?.status === "running" && session.currentStep < 4

  return {
    id: session.id || generateSessionId(),
    authorityKey: session.authorityKey,
    visibility: session.visibility === "hidden" ? "hidden" : "visible",
    lifecycle: session.lifecycle || "draft",
    currentStep: restoreProcessingStep ? 4 : session.currentStep || 1,
    queueItems: sanitizeQueueItems(session.queueItems),
    selectedPreset: session.selectedPreset || DEFAULT_PRESET,
    customBasePreset,
    presetConfig: session.presetConfig || DEFAULT_PRESETS[DEFAULT_PRESET],
    customOptions: session.customOptions || {},
    processingState: session.processingState || { ...INITIAL_PROCESSING_STATE },
    results: Array.isArray(session.results) ? session.results : [],
    openDetail:
      session.openDetail && typeof session.openDetail === "object"
        ? session.openDetail
        : null,
    firstSourceAddMode: isFirstSourceQuickIngestKind(
      session.firstSourceAddMode
    )
      ? session.firstSourceAddMode
      : null,
    conferenceBatchMetadata: session.conferenceBatchMetadata ?? null,
    badge: {
      queueCount: Math.max(
        0,
        normalizeCountLike(session.badge?.queueCount) ?? sanitizeQueueItems(session.queueItems).length
      ),
      hasRecentFailure: Boolean(session.badge?.hasRecentFailure),
    },
    resultSummary: {
      ...INITIAL_RESULT_SUMMARY,
      ...(session.resultSummary || {}),
    },
    tracking: sanitizeTracking(session.tracking),
    errorMessage: session.errorMessage || null,
    createdAt,
    updatedAt,
    completedAt:
      typeof session.completedAt === "number" && Number.isFinite(session.completedAt)
        ? session.completedAt
        : null,
  }
}

const normalizeCountLike = (value: unknown): number | null => {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    return null
  }
  return Math.floor(value)
}

const buildPersistedState = (
  session: QuickIngestSessionRecord | null,
  recentImports: RecentImport[]
): QuickIngestSessionPersistedState => {
  const storedSession = sanitizeSession(session)
  if (storedSession) {
    storedSession.results = storedSession.results.map(result => {
      if (!result.omitDataOnReload) return result
      const { data, ...receipt } = result
      if (result.status === "error" || result.outcome === "skipped") {
        const { code, extraction_failures, errors, db_message } = extractCompletedIngestJobPayload(data) ?? {}
        const accountLocked = result.status === "error" && result.httpStatus === 423 && code === "account_locked"
        return { ...receipt, data: { extraction_failures, errors, db_message, code: accountLocked ? code : undefined } }
      }
      return receipt
    })
  }
  return { session: storedSession, recentImports: sanitizeRecentImports(recentImports) }
}

export const createEmptyQuickIngestSession = (): QuickIngestSessionRecord => {
  const now = Date.now()
  return {
    id: generateSessionId(),
    visibility: "visible",
    lifecycle: "draft",
    currentStep: 1,
    queueItems: [],
    selectedPreset: DEFAULT_PRESET,
    customBasePreset: DEFAULT_PRESET,
    presetConfig: DEFAULT_PRESETS[DEFAULT_PRESET],
    customOptions: {},
    processingState: { ...INITIAL_PROCESSING_STATE },
    results: [],
    openDetail: null,
    firstSourceAddMode: null,
    conferenceBatchMetadata: null,
    badge: {
      queueCount: 0,
      hasRecentFailure: false,
    },
    resultSummary: { ...INITIAL_RESULT_SUMMARY },
    tracking: undefined,
    errorMessage: null,
    createdAt: now,
    updatedAt: now,
    completedAt: null,
  }
}

const createInitialState = (): QuickIngestSessionPersistedState & {
  triggerSummary: QuickIngestTriggerSummary
} => ({
  session: null,
  recentImports: [],
  triggerSummary: buildTriggerSummary(null)
})

const withSessionUpdate = (
  set: (
    partial:
      | QuickIngestSessionState
      | Partial<QuickIngestSessionState>
      | ((state: QuickIngestSessionState) => QuickIngestSessionState | Partial<QuickIngestSessionState>)
  ) => void,
  resolver: (current: QuickIngestSessionRecord | null) => QuickIngestSessionRecord | null
) => {
  set((state) => {
    const session = sanitizeSession(resolver(state.session))
    return {
      session,
      recentImports: withRecentImport(state.recentImports, session),
      triggerSummary: buildTriggerSummary(session)
    }
  })
}

export const createQuickIngestSessionStore = (
  storage = createSessionStorage()
) => {
  let authorityRevision = 0
  let quarantined: QuickIngestSessionRecord | null = null
  let quarantinedImports: RecentImport[] = []
  const guardedStorage: StateStorage = {
    ...storage,
    getItem: (name) => {
      const revision = authorityRevision
      const value = storage.getItem(name)
      return value && typeof value === "object" && "then" in value
        ? Promise.resolve(value).then(result => revision === authorityRevision ? result : null)
        : value
    },
  }
  return createWithEqualityFn<QuickIngestSessionState>()(
    persist(
      (set, get) => {
        const replace = (patch: Partial<QuickIngestSessionState>) => {
          const generation = get().generation + 1
          set({ ...patch, generation, ...actions(generation) })
        }
        // Each published action belongs to one authority/session generation.
        // An async caller retaining it cannot mutate a replacement session.
        const actions = (generation: number) => {
          const isCurrent = () => get().generation === generation && Boolean(get().authorityKey)
          return {
            createDraftSession: (seed) => {
              if (!isCurrent()) throw new Error("Verify the current account before starting Quick Ingest.")
              authorityRevision += 1
              quarantined = null
              const next = sanitizeSession({
            ...createEmptyQuickIngestSession(),
            ...(seed || {}),
            authorityKey: get().authorityKey!,
            updatedAt: Date.now(),
          })
              replace({
                session: next,
                recentImports: withRecentImport(
                  withRecentImport(get().recentImports, get().session),
                  next
                ),
                triggerSummary: buildTriggerSummary(next)
              })
              return next as QuickIngestSessionRecord
            },
            upsertSession: (next) => {
          if (!isCurrent()) return
          withSessionUpdate(set, (current) => {
            if (!current || (next.id && next.id !== current.id)) return current
            const base = current
            return {
              ...base,
              ...next,
              authorityKey: base.authorityKey,
              badge: {
                ...base.badge,
                ...(next.badge || {}),
              },
              resultSummary: {
                ...base.resultSummary,
                ...(next.resultSummary || {}),
              },
              tracking:
                next.lifecycle === "draft"
                  ? undefined
                  : next.tracking === undefined
                  ? base.tracking
                  : mergeTracking(base.tracking, next.tracking),
              updatedAt: Date.now(),
            }
          })
        },
            showSession: () => {
          if (!isCurrent()) return
          if (!get().session) { get().createDraftSession(); return }
          withSessionUpdate(set, (current) => {
            if (!current) return null
            return {
              ...current,
              visibility: "visible",
              updatedAt: Date.now(),
            }
          })
        },
            hideSession: () => {
          if (!isCurrent()) return
          withSessionUpdate(set, (current) => {
            if (!current) return current
            return {
              ...current,
              visibility: "hidden",
              updatedAt: Date.now(),
            }
          })
        },
            markProcessingTracking: (tracking) => {
          if (!isCurrent()) return
          withSessionUpdate(set, (current) => {
            if (!current) return null
            const base = current
            return {
              ...base,
              lifecycle: "processing",
              tracking: mergeTracking(base.tracking, {
                ...tracking,
                startedAt:
                  tracking.startedAt || base.tracking?.startedAt || Date.now(),
              }),
              updatedAt: Date.now(),
            }
          })
        },
            markInterrupted: (reason) => {
          if (!isCurrent()) return
          withSessionUpdate(set, (current) => {
            if (!current) return current
            return {
              ...current,
              lifecycle: "interrupted",
              badge: {
                ...current.badge,
                hasRecentFailure: true,
              },
              resultSummary: {
                ...current.resultSummary,
                status: "error",
                errorMessage: reason || "Quick ingest was interrupted.",
              },
              errorMessage: reason || "Quick ingest was interrupted.",
              updatedAt: Date.now(),
            }
          })
        },
            updateRecentImport: (id, patch) => {
              if (!isCurrent()) return
              set((state) => ({
                recentImports: state.recentImports.map((item) =>
                  item.id === id &&
                  item.authorityKey === state.authorityKey &&
                  // Completed session results already reconcile retries per source.
                  // Historical job unions also contain superseded attempts.
                  !(
                    item.completedAt != null &&
                    ["completed", "partial_failure", "cancelled"].includes(item.lifecycle)
                  )
                    ? {
                        ...item,
                        lifecycle: patch.lifecycle,
                        savedMediaIds: positiveIds([
                          ...item.savedMediaIds,
                          ...patch.savedMediaIds
                        ]),
                        updatedAt: Date.now()
                      }
                    : item
                )
              }))
            },
            clearSession: () => {
              if (get().generation !== generation) return
              authorityRevision += 1
              quarantined = null
              replace({
              session: null,
              triggerSummary: buildTriggerSummary(null),
            })
            },
            replaceWithNewDraft: (seed) => {
          if (!isCurrent()) throw new Error("Verify the current account before starting Quick Ingest.")
          get().clearSession()
          return get().createDraftSession(seed)
        }
          } satisfies Omit<QuickIngestSessionState, keyof QuickIngestSessionPersistedState | "triggerSummary" | "authorityKey" | "generation" | "setAuthority">
        }
        return {
          ...createInitialState(),
          authorityKey: null,
          generation: 0,
          ...actions(0),
          setAuthority: (key, retainSession = false) => {
            if (key && get().authorityKey === key) return
            if (get().authorityKey || !key) authorityRevision += 1
            if (retainSession) {
              quarantined = get().session || quarantined
              quarantinedImports = get().recentImports.length
                ? get().recentImports
                : quarantinedImports
            } else if (get().authorityKey || !key) {
              quarantined = null
              quarantinedImports = []
            }
            const session = key && quarantined?.authorityKey === key ? quarantined : null
            const recentImports = key
              ? quarantinedImports.filter((item) => item.authorityKey === key)
              : []
            if (key) {
              quarantined = null
              quarantinedImports = []
            }
            replace({
              authorityKey: key,
              session,
              recentImports,
              triggerSummary: buildTriggerSummary(session)
            })
          }
        }
      },
      {
        name: STORAGE_KEY,
        // Baseline version so future shape changes can migrate instead of discarding
        // persisted state (see apps/FRONTEND_AUDIT.md §6 / TASK-12102).
        version: 2,
        migrate: (persisted) => persisted as any,
        storage: createJSONStorage(() => guardedStorage),
        partialize: (state) =>
          buildPersistedState(
            state.session || quarantined,
            state.authorityKey ? state.recentImports : quarantinedImports
          ),
        merge: (persistedState, currentState) => {
          const nextSession = sanitizeSession(
            (persistedState as QuickIngestSessionPersistedState | undefined)?.session ||
              null
          )
          const incoming = sanitizeRecentImports(
            (persistedState as QuickIngestSessionPersistedState | undefined)
              ?.recentImports
          )
          quarantinedImports = currentState.authorityKey ? [] : incoming
          quarantined = currentState.authorityKey ? null : nextSession
          const visible = currentState.session || (nextSession?.authorityKey === currentState.authorityKey ? nextSession : null)
          return {
            ...currentState,
            session: visible,
            recentImports: withRecentImport(
              [
                ...currentState.recentImports,
                ...incoming.filter(
                  (item) =>
                    item.authorityKey === currentState.authorityKey &&
                    !currentState.recentImports.some(
                      (existing) => existing.id === item.id
                    )
                )
              ].slice(0, 10),
              visible
            ),
            triggerSummary: buildTriggerSummary(visible)
          }
        }
      }
    )
  )
}

export const useQuickIngestSessionStore = createQuickIngestSessionStore()

if (typeof window !== "undefined" && process.env.NODE_ENV !== "production") {
  // Expose for debugging/tests only.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any -- Playwright/debug window store hook
  ;(window as any).__tldw_useQuickIngestSessionStore = useQuickIngestSessionStore
}
